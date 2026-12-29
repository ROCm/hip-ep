#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Primitive scaled-dot-product attention, as diffusers exports it, against CPU.

The graph is Transpose / scale / MatMul / Softmax / MatMul over the
projections, which hip-fusion-transform folds into one MultiHeadAttention that
runs on its flash kernel. The cases are the SD1.5 UNet's self- and
cross-attention at its head sizes 40, 80 and 160, the scale in each place an
export puts it, and the UNet's 64x64 level at full size.

TestHeadsMajorAttention covers graphs with an op between the head split and
the matmul, as SD3.5 and FLUX.1 export them: Q and K, or all three, are
[B, N, S, H] tensors, which the kernel then reads in place.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

F16 = TensorProto.FLOAT16


def _const(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def _make_attention_model(batch, sq, skv, heads, head_dim, scale_at="split"):
    """SD-style attention over [B, S, N*H] projections, BSNH in and out.

    scale_at places the 1/sqrt(head_dim) factor: "split" multiplies Q and K^T
    by head_dim^-1/4 each, as diffusers does; "div" divides the scores by
    sqrt(head_dim); "reciprocal" multiplies them by Reciprocal(sqrt(head_dim)).
    """
    hidden = heads * head_dim
    q = helper.make_tensor_value_info("q", F16, [batch, sq, hidden])
    k = helper.make_tensor_value_info("k", F16, [batch, skv, hidden])
    v = helper.make_tensor_value_info("v", F16, [batch, skv, hidden])
    out = helper.make_tensor_value_info("out", F16, [batch, sq, hidden])
    inits = [
        _const("split", np.array([batch, -1, heads, head_dim], np.int64)),
        _const("merge", np.array([batch, sq, hidden], np.int64)),
    ]
    nodes = [
        helper.make_node("Reshape", ["q", "split"], ["qr"]),
        helper.make_node("Transpose", ["qr"], ["qt"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["k", "split"], ["kr"]),
        helper.make_node("Transpose", ["kr"], ["kt"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["v", "split"], ["vr"]),
        helper.make_node("Transpose", ["vr"], ["vt"], perm=[0, 2, 1, 3]),
    ]
    query, key, scores = "qt", "kt", "scores"
    if scale_at == "split":
        inits.append(_const("s", np.array([head_dim**-0.25], np.float16)))
        nodes += [
            helper.make_node("Mul", ["qt", "s"], ["qs"]),
            helper.make_node("Mul", ["kt", "s"], ["ks"]),
        ]
        query, key = "qs", "ks"
    nodes.append(helper.make_node("MatMul", [query, key], ["scores"]))
    if scale_at == "div":
        inits.append(_const("d", np.array(np.sqrt(head_dim), np.float16)))
        nodes.append(helper.make_node("Div", ["scores", "d"], ["scaled"]))
        scores = "scaled"
    elif scale_at == "reciprocal":
        inits.append(_const("d", np.array([np.sqrt(head_dim)], np.float16)))
        nodes += [
            helper.make_node("Reciprocal", ["d"], ["r"]),
            helper.make_node("Mul", ["scores", "r"], ["scaled"]),
        ]
        scores = "scaled"
    nodes += [
        helper.make_node("Softmax", [scores], ["probs"], axis=-1),
        helper.make_node("MatMul", ["probs", "vt"], ["o"]),
        helper.make_node("Transpose", ["o"], ["ot"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["ot", "merge"], ["out"]),
    ]
    return make_model_from_nodes(nodes, [q, k, v], [out], initializers=inits)


def _run(model_runner, batch, sq, skv, heads, head_dim, scale_at="split"):
    model = _make_attention_model(batch, sq, skv, heads, head_dim, scale_at)
    rng = np.random.default_rng(11)
    hidden = heads * head_dim
    q = rng.standard_normal((batch, sq, hidden)).astype(np.float16)
    k = rng.standard_normal((batch, skv, hidden)).astype(np.float16)
    v = rng.standard_normal((batch, skv, hidden)).astype(np.float16)
    actual, expected = model_runner.run_sample(model, [q, k, v])
    # The reference rounds the scaled operands and the scores to fp16 before
    # the softmax; the flash kernel accumulates the scores in fp32.
    compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)


class TestDecomposedAttention:
    @pytest.mark.parametrize(
        "sq,skv,head_dim",
        [
            (256, 256, 40),  # 64x64 level, self
            (256, 77, 40),  # 64x64 level, cross
            (128, 128, 80),  # 32x32 level
            (64, 64, 160),  # 16x16 / 8x8 levels
            (64, 77, 160),
        ],
    )
    def test_sd_attention(self, model_runner, sq, skv, head_dim):
        _run(model_runner, 2, sq, skv, 8, head_dim)

    @pytest.mark.parametrize("scale_at", ["split", "div", "reciprocal"])
    def test_scale_placement(self, model_runner, scale_at):
        _run(model_runner, 2, 128, 77, 8, 80, scale_at)

    def test_full_resolution(self, model_runner):
        """The 64x64 level of a 512x512 image, one batch item: 4096 queries
        and keys, the size the fusion is for."""
        _run(model_runner, 1, 4096, 4096, 8, 40)


def _make_heads_major_model(batch, sq, skv, heads, head_dim, joint, runtime_scale):
    """Attention with a per-channel gain on Q and K after the head split.

    joint also concatenates a second stream to Q, K and V along the sequence,
    so no [B, S, N, H] tensor is behind any of them. Q and K^T are multiplied
    by head_dim^-1/4, a constant or, with runtime_scale, a graph input.
    """
    hidden = heads * head_dim
    names = ["q", "k", "v"]
    lengths = {"q": sq, "k": skv, "v": skv}
    inits = [
        _const("split", np.array([batch, -1, heads, head_dim], np.int64)),
        _const("merge", np.array([batch, -1, hidden], np.int64)),
        _const("gain", np.linspace(0.5, 1.5, head_dim).astype(np.float16)),
    ]
    inputs, nodes = [], []
    for n in names:
        streams = []
        for tag in ["", "2"] if joint else [""]:
            t = n + tag
            length = 32 if tag else lengths[n]
            inputs.append(
                helper.make_tensor_value_info(t, F16, [batch, length, hidden])
            )
            nodes += [
                helper.make_node("Reshape", [t, "split"], [t + "_r"]),
                helper.make_node(
                    "Transpose", [t + "_r"], [t + "_t"], perm=[0, 2, 1, 3]
                ),
            ]
            if n != "v":
                nodes.append(helper.make_node("Mul", [t + "_t", "gain"], [t + "_g"]))
            streams.append(t + ("_t" if n == "v" else "_g"))
        nodes.append(
            helper.make_node("Concat", streams, [n + "_h"], axis=2)
            if joint
            else helper.make_node("Identity", streams, [n + "_h"])
        )
    if runtime_scale:
        inputs.append(helper.make_tensor_value_info("s", F16, [1]))
    else:
        inits.append(_const("s", np.array([head_dim**-0.25], np.float16)))
    nodes += [
        helper.make_node("Transpose", ["k_h"], ["k_ht"], perm=[0, 1, 3, 2]),
        helper.make_node("Mul", ["q_h", "s"], ["qs"]),
        helper.make_node("Mul", ["k_ht", "s"], ["ks"]),
        helper.make_node("MatMul", ["qs", "ks"], ["scores"]),
        helper.make_node("Softmax", ["scores"], ["probs"], axis=-1),
        helper.make_node("MatMul", ["probs", "v_h"], ["o"]),
        helper.make_node("Transpose", ["o"], ["ot"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["ot", "merge"], ["out"]),
    ]
    total = sq + (32 if joint else 0)
    out = helper.make_tensor_value_info("out", F16, [batch, total, hidden])
    return make_model_from_nodes(nodes, inputs, [out], initializers=inits)


def _run_heads_major(
    model_runner, batch, sq, skv, heads, head_dim, joint=False, runtime_scale=False
):
    model = _make_heads_major_model(
        batch, sq, skv, heads, head_dim, joint, runtime_scale
    )
    rng = np.random.default_rng(13)
    data = [
        np.array([head_dim**-0.25], np.float16)
        if i.name == "s"
        else rng.standard_normal(
            [d.dim_value for d in i.type.tensor_type.shape.dim]
        ).astype(np.float16)
        for i in model.graph.input
    ]
    actual, expected = model_runner.run_sample(model, data)
    compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)


class TestHeadsMajorAttention:
    @pytest.mark.parametrize("joint", [False, True], ids=["one_stream", "joint"])
    @pytest.mark.parametrize("runtime_scale", [False, True], ids=["const", "runtime"])
    def test_sd35_form(self, model_runner, joint, runtime_scale):
        _run_heads_major(model_runner, 2, 256, 256, 6, 64, joint, runtime_scale)

    @pytest.mark.parametrize(
        "sq,skv,head_dim",
        [
            (256, 77, 40),
            (100, 300, 80),
            (70, 130, 96),
            (336, 336, 128),
            (64, 77, 160),
        ],
    )
    def test_tiles(self, model_runner, sq, skv, head_dim):
        """Every tile width, with partial query blocks and key tiles."""
        _run_heads_major(model_runner, 2, sq, skv, 6, head_dim, joint=True)

    def test_full_resolution(self, model_runner):
        """The image tokens of a 1024x1024 image, one batch item."""
        _run_heads_major(model_runner, 1, 4096, 4096, 8, 64)

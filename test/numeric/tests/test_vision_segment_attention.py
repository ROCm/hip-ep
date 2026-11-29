#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Frame-masked vision self-attention written out as MatMul / Softmax.

Qwen-VL style vision encoders exported without a fused attention op spell each
block's attention as

    q, k, v : [patches, heads, dim]
    scores  = MatMul(Transpose(q, 1,0,2), Transpose(k, 1,2,0))
    probs   = Softmax(Where(Equal(ids[:, None], ids[None, :]), scores * scale, fill))
    out     = Reshape(Transpose(MatMul(probs, Transpose(v, 1,0,2)), 1,0,2), [-1, heads * dim])

with `ids` the per-patch frame index, so a patch attends only to its own
frame. hip-fusion-transform folds the chain into one flash-attention op that
skips the cross-frame scores; these cases pin its numerics for one frame (the
single-image case), several frames (block diagonal), head dims that are and
are not multiples of 16, sequence lengths that are not tile multiples, and the
encoder's own size.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _make_model(
    seq: int, heads: int, dim: int, fill: float = -65504.0, dynamic: bool = False
):
    # dynamic: a symbolic sequence axis, as the encoder's patch count is; the
    # compiler then sizes each intermediate buffer from tensor.dim queries.
    s = "patches" if dynamic else seq
    tp = np_to_onnx_type(np.float16)
    q = helper.make_tensor_value_info("q", tp, [s, heads, dim])
    k = helper.make_tensor_value_info("k", tp, [s, heads, dim])
    v = helper.make_tensor_value_info("v", tp, [s, heads, dim])
    ids = helper.make_tensor_value_info("ids", np_to_onnx_type(np.int64), [s])
    out = helper.make_tensor_value_info("out", tp, [s, heads * dim])
    initializers = [
        numpy_helper.from_array(np.array(dim**-0.5, dtype=np.float16), "scale"),
        numpy_helper.from_array(np.array(fill, dtype=np.float16), "fill"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axis0"),
        numpy_helper.from_array(
            np.array([-1, heads * dim], dtype=np.int64), "out_shape"
        ),
    ]
    nodes = [
        helper.make_node("Transpose", ["q"], ["qt"], perm=[1, 0, 2]),
        helper.make_node("Transpose", ["k"], ["kt"], perm=[1, 2, 0]),
        helper.make_node("Transpose", ["v"], ["vt"], perm=[1, 0, 2]),
        helper.make_node("MatMul", ["qt", "kt"], ["scores"]),
        helper.make_node("Mul", ["scores", "scale"], ["scaled"]),
        helper.make_node("Unsqueeze", ["ids", "axis1"], ["row_ids"]),
        helper.make_node("Unsqueeze", ["ids", "axis0"], ["col_ids"]),
        helper.make_node("Equal", ["row_ids", "col_ids"], ["mask"]),
        helper.make_node("Where", ["mask", "scaled", "fill"], ["masked"]),
        helper.make_node("Softmax", ["masked"], ["probs"], axis=-1),
        helper.make_node("MatMul", ["probs", "vt"], ["ctx"]),
        helper.make_node("Transpose", ["ctx"], ["ctx_t"], perm=[1, 0, 2]),
        helper.make_node("Reshape", ["ctx_t", "out_shape"], ["out"]),
    ]
    return make_model_from_nodes(nodes, [q, k, v, ids], [out], initializers)


def _frame_ids(seq: int, frames: int) -> np.ndarray:
    return (np.arange(seq, dtype=np.int64) * frames) // seq


def _inputs(seq, heads, dim, frames, seed):
    rng = np.random.default_rng(seed)
    q, k, v = (
        rng.uniform(-1, 1, [seq, heads, dim]).astype(np.float16) for _ in range(3)
    )
    return [q, k, v, _frame_ids(seq, frames)]


class TestVisionSegmentAttention:
    @pytest.mark.parametrize(
        "seq,heads,dim,frames",
        [
            (256, 16, 72, 1),  # one image, the encoder's head shape
            (256, 16, 72, 2),  # two frames: block diagonal
            (300, 4, 72, 3),  # length not a tile multiple, uneven frames
            (130, 2, 64, 2),  # head dim a multiple of 16
            (96, 2, 80, 4),  # frames shorter than one KV tile
            (7292, 16, 72, 1),  # Qwen3.8-Flash-Next vision: 1823 image tokens x 4
        ],
    )
    def test_fp16(self, model_runner, seq, heads, dim, frames):
        model = _make_model(seq, heads, dim)
        actual, expected = model_runner.run_sample(
            model, _inputs(seq, heads, dim, frames, seed=seq + frames)
        )
        compare_outputs(actual, expected, atol=2e-3)

    @pytest.mark.parametrize("seq,frames", [(256, 1), (300, 3), (7292, 1)])
    def test_fp16_dynamic_patches(self, model_runner, seq, frames):
        model = _make_model(seq, 16, 72, fill=float("-inf"), dynamic=True)
        actual, expected = model_runner.run_sample(
            model, _inputs(seq, 16, 72, frames, seed=seq * 7 + frames)
        )
        compare_outputs(actual, expected, atol=2e-3)

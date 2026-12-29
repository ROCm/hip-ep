#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Frame-masked vision self-attention, as Qwen-VL style vision encoders export
it: head-major transposes of Q/K/V [S, H, D], Q @ K^T, Mul(scale), a
Where(Equal(ids, ids^T)) frame mask, Softmax, @ V and the transpose back.

hip-fusion-transform folds the chain into one hip.multi_head_attention with an
id mask, which runs the flash prefill kernel (one patch takes the decomposed
path). The cases cover one frame (every key kept), several frames (block
diagonal, frame edges inside and across KV tiles), the vision encoder's
sequence length and head size, and a single patch.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _make_model(seq: int, heads: int, dim: int):
    tp = np_to_onnx_type(np.float16)
    q = helper.make_tensor_value_info("q", tp, [seq, heads, dim])
    k = helper.make_tensor_value_info("k", tp, [seq, heads, dim])
    v = helper.make_tensor_value_info("v", tp, [seq, heads, dim])
    ids = helper.make_tensor_value_info("ids", np_to_onnx_type(np.int64), [seq])
    out = helper.make_tensor_value_info("out", tp, [seq, heads, dim])
    initializers = [
        numpy_helper.from_array(np.array(dim**-0.5, dtype=np.float16), "scale"),
        numpy_helper.from_array(np.array(-np.inf, dtype=np.float16), "fill"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axis0"),
    ]
    nodes = [
        helper.make_node("Transpose", ["q"], ["qt"], perm=[1, 0, 2]),
        helper.make_node("Transpose", ["k"], ["kt"], perm=[1, 2, 0]),
        helper.make_node("MatMul", ["qt", "kt"], ["scores"]),
        helper.make_node("Mul", ["scores", "scale"], ["scaled"]),
        helper.make_node("Unsqueeze", ["ids", "axis1"], ["row_ids"]),
        helper.make_node("Unsqueeze", ["ids", "axis0"], ["col_ids"]),
        helper.make_node("Equal", ["row_ids", "col_ids"], ["mask"]),
        helper.make_node("Where", ["mask", "scaled", "fill"], ["masked"]),
        helper.make_node("Softmax", ["masked"], ["probs"], axis=-1),
        helper.make_node("Transpose", ["v"], ["vt"], perm=[1, 0, 2]),
        helper.make_node("MatMul", ["probs", "vt"], ["ctx"]),
        helper.make_node("Transpose", ["ctx"], ["out"], perm=[1, 0, 2]),
    ]
    return make_model_from_nodes(nodes, [q, k, v, ids], [out], initializers)


def _frame_ids(seq: int, frames: int) -> np.ndarray:
    return (np.arange(seq, dtype=np.int64) * frames) // seq


class TestVisionAttention:
    @pytest.mark.parametrize(
        "seq,heads,dim,frames",
        [
            (7296, 2, 72, 1),  # the vision encoder: one image, nothing masked
            (7296, 2, 72, 2),  # two frames, the edge at a KV tile boundary
            (7296, 1, 72, 5),  # frame edges inside query and KV tiles
            (300, 4, 72, 3),  # sequence not a multiple of the tile
            (32, 2, 144, 2),
            (32, 2, 160, 2),
            (256, 2, 64, 4),  # unpadded head size
            (1, 16, 72, 1),  # one patch: the decomposed path
        ],
    )
    def test_fp16(self, model_runner, seq, heads, dim, frames):
        model = _make_model(seq, heads, dim)
        rng = np.random.default_rng(17)
        q, k, v = (
            rng.uniform(-2, 2, [seq, heads, dim]).astype(np.float16) for _ in range(3)
        )
        actual, expected = model_runner.run_sample(
            model, [q, k, v, _frame_ids(seq, frames)]
        )
        compare_outputs(actual, expected, atol=4e-3)

    @pytest.mark.parametrize("case", ["zero_scale", "finite_fill", "large_values"])
    def test_extreme_attention(self, model_runner, case):
        seq, heads, dim = 64, 2, 16
        model = _make_model(seq, heads, dim)
        for init in model.graph.initializer:
            if init.name == "scale":
                init.CopyFrom(
                    numpy_helper.from_array(
                        np.array(0 if case == "zero_scale" else 1, dtype=np.float16),
                        "scale",
                    )
                )
            if init.name == "fill" and case == "finite_fill":
                init.CopyFrom(
                    numpy_helper.from_array(np.array(-65504, dtype=np.float16), "fill")
                )
        q = np.zeros((seq, heads, dim), dtype=np.float16)
        k = np.zeros_like(q)
        v = np.zeros_like(q)
        ids = np.zeros(seq, dtype=np.int64)
        if case == "zero_scale":
            q[:, :, 0] = 1
            k[0, :, 0] = 8
            v[0] = 1
        elif case == "finite_fill":
            q[:, :, 0] = 1
            k[:, :, 0] = -65504
            v[0] = 1
            ids[:] = np.arange(seq)
        else:
            v[:] = 2048
        actual, expected = model_runner.run_sample(model, [q, k, v, ids])
        compare_outputs(actual, expected, atol=1e-3)

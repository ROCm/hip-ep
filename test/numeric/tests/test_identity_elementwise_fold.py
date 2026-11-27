#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Elementwise ops against a splat identity: x + 0, x - 0, x * 1, x / 1.

hip-fold-identity-elementwise drops these and forwards x. The attention case is the
torch.baddbmm(zeros, q, k^T, beta=0, alpha=scale) export, whose constant-folded
zero tensor is as large as the scores. The other cases pin the shapes the fold
must leave alone: a constant that broadcasts x to a larger shape, a zero on the
left of a Sub, a one on the left of a Div.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _make_baddbmm_attention_model(dtype, heads: int, seq: int, dim: int):
    tp = np_to_onnx_type(dtype)
    q = helper.make_tensor_value_info("q", tp, [heads, seq, dim])
    kt = helper.make_tensor_value_info("kt", tp, [heads, dim, seq])
    v = helper.make_tensor_value_info("v", tp, [heads, seq, dim])
    out = helper.make_tensor_value_info("out", tp, [heads, seq, dim])
    initializers = [
        numpy_helper.from_array(np.array(dim**-0.5, dtype=dtype), "scale"),
        numpy_helper.from_array(np.zeros([heads, seq, seq], dtype=dtype), "zeros"),
    ]
    nodes = [
        helper.make_node("MatMul", ["q", "kt"], ["scores"]),
        helper.make_node("Mul", ["scores", "scale"], ["scaled"]),
        helper.make_node("Add", ["scaled", "zeros"], ["biased"]),
        helper.make_node("Softmax", ["biased"], ["probs"], axis=-1),
        helper.make_node("MatMul", ["probs", "v"], ["out"]),
    ]
    return make_model_from_nodes(nodes, [q, kt, v], [out], initializers)


def _make_chain_model(dtype, shape):
    """(0 + x) - 0, then 1 * that / 1, then a Relu so the result is computed."""
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("x", tp, shape)
    y = helper.make_tensor_value_info("y", tp, shape)
    initializers = [
        numpy_helper.from_array(np.zeros([shape[-1]], dtype=dtype), "zero_row"),
        numpy_helper.from_array(np.array(0, dtype=dtype), "zero"),
        numpy_helper.from_array(np.ones([1, shape[-1]], dtype=dtype), "one_row"),
        numpy_helper.from_array(np.array(1, dtype=dtype), "one"),
    ]
    nodes = [
        helper.make_node("Add", ["zero_row", "x"], ["a"]),
        helper.make_node("Sub", ["a", "zero"], ["s"]),
        helper.make_node("Mul", ["one_row", "s"], ["m"]),
        helper.make_node("Div", ["m", "one"], ["d"]),
        helper.make_node("Relu", ["d"], ["y"]),
    ]
    return make_model_from_nodes(nodes, [x], [y], initializers)


def _make_not_identity_model(dtype):
    """Ops whose result is not x: zeros that broadcast x from [1, 8] to [4, 8],
    0 - x, and 1 / x."""
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("x", tp, [1, 8])
    grown = helper.make_tensor_value_info("grown", tp, [4, 8])
    negated = helper.make_tensor_value_info("negated", tp, [1, 8])
    inverted = helper.make_tensor_value_info("inverted", tp, [1, 8])
    initializers = [
        numpy_helper.from_array(np.zeros([4, 8], dtype=dtype), "zeros"),
        numpy_helper.from_array(np.array(0, dtype=dtype), "zero"),
        numpy_helper.from_array(np.array(1, dtype=dtype), "one"),
    ]
    nodes = [
        helper.make_node("Add", ["x", "zeros"], ["grown"]),
        helper.make_node("Sub", ["zero", "x"], ["negated"]),
        helper.make_node("Div", ["one", "x"], ["inverted"]),
    ]
    return make_model_from_nodes(nodes, [x], [grown, negated, inverted], initializers)


class TestIdentityElementwiseFold:
    @pytest.mark.parametrize(
        "dtype,heads,seq,dim,atol",
        [
            (np.float32, 1, 256, 64, 1e-4),
            (np.float32, 2, 1024, 128, 1e-4),
            (np.float16, 4, 256, 64, 2e-3),
        ],
    )
    def test_baddbmm_attention(self, model_runner, dtype, heads, seq, dim, atol):
        model = _make_baddbmm_attention_model(dtype, heads, seq, dim)
        rng = np.random.default_rng(17)
        q = rng.uniform(-1, 1, [heads, seq, dim]).astype(dtype)
        kt = rng.uniform(-1, 1, [heads, dim, seq]).astype(dtype)
        v = rng.uniform(-1, 1, [heads, seq, dim]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [q, kt, v])
        compare_outputs(actual, expected, atol=atol)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_identity_chain(self, model_runner, dtype):
        shape = [3, 5, 16]
        model = _make_chain_model(dtype, shape)
        rng = np.random.default_rng(23)
        x = rng.uniform(-8, 8, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_not_identities(self, model_runner):
        model = _make_not_identity_model(np.float32)
        rng = np.random.default_rng(29)
        x = rng.uniform(0.5, 4, [1, 8]).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-6)

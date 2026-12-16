#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""MatMul with one A shared by a batched B: [M, K] x [batch, K, N].

ONNX MatMul broadcasts the batch dims, so the result is [batch, M, N]. The
runtime has to read the same A for every batch element and step B by K * N.
A rank-2 A and an A with a unit batch dim both take that path, in f32 and
f16; other element types do not take it and are not covered here.

The batch is static in most cases. The dynamic cases give B and the output a
symbolic batch dim, so the result is sized from B's runtime extent, and run
batch 1 as well as a batch above M. Dynamic leading dims on both A and B are
a known gap and are not covered.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

# (M, K, N): a 1x1-convolution-like shape, a tiny one, and extents that are
# not multiples of the tile sizes.
SHAPES = [(64, 32, 49), (8, 16, 8), (5, 7, 3), (128, 96, 196)]
# A batch above M as well: a result buffer sized from M would be too small.
BATCHES = [2, 5, 9]
A_FORMS = {"rank2": lambda m, k: [m, k], "unit": lambda m, k: [1, m, k]}


def _model(a_shape, b_shape, dtype, a_const, rng, batch_dim=None):
    """`batch_dim` names a symbolic batch for B and Y instead of b_shape[0]."""
    tp = np_to_onnx_type(dtype)
    batch = b_shape[0] if batch_dim is None else batch_dim
    out_shape = [batch, a_shape[-2], b_shape[-1]]
    a = rng.uniform(-1, 1, a_shape).astype(dtype)
    inputs = [helper.make_tensor_value_info("B", tp, [batch, *b_shape[1:]])]
    inits = []
    if a_const:
        inits.append(numpy_helper.from_array(a, name="A"))
    else:
        inputs.insert(0, helper.make_tensor_value_info("A", tp, a_shape))
    node = helper.make_node("MatMul", ["A", "B"], ["Y"])
    model = make_model_from_nodes(
        [node],
        inputs,
        [helper.make_tensor_value_info("Y", tp, out_shape)],
        initializers=inits,
    )
    return model, a


class TestMatMulSharedA:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["fp32", "fp16"])
    @pytest.mark.parametrize("batch", BATCHES)
    @pytest.mark.parametrize("form", list(A_FORMS))
    @pytest.mark.parametrize("m, k, n", SHAPES)
    def test_shared_a_constant(self, model_runner, m, k, n, form, batch, dtype):
        rng = np.random.default_rng(11)
        model, _ = _model(A_FORMS[form](m, k), [batch, k, n], dtype, True, rng)
        b = rng.uniform(-1, 1, [batch, k, n]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [b], reference="cpu")
        tol = 2e-3 if dtype == np.float16 else 1e-4
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["fp32", "fp16"])
    @pytest.mark.parametrize("form", list(A_FORMS))
    def test_shared_a_runtime_input(self, model_runner, form, dtype):
        """A is a graph input rather than an initializer."""
        rng = np.random.default_rng(13)
        m, k, n, batch = 16, 24, 20, 3
        model, a = _model(A_FORMS[form](m, k), [batch, k, n], dtype, False, rng)
        b = rng.uniform(-1, 1, [batch, k, n]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [a, b], reference="cpu")
        tol = 2e-3 if dtype == np.float16 else 1e-4
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["fp32", "fp16"])
    @pytest.mark.parametrize("batch", [1, 2, 9])
    @pytest.mark.parametrize("a_const", [True, False], ids=["const", "input"])
    @pytest.mark.parametrize("form", list(A_FORMS))
    def test_shared_a_dynamic_batch(self, model_runner, form, a_const, batch, dtype):
        """B's batch is symbolic, so Y is sized from its runtime extent."""
        rng = np.random.default_rng(17)
        m, k, n = 8, 16, 49
        model, a = _model(
            A_FORMS[form](m, k), [batch, k, n], dtype, a_const, rng, "batch"
        )
        b = rng.uniform(-1, 1, [batch, k, n]).astype(dtype)
        inputs = [b] if a_const else [a, b]
        actual, expected = model_runner.run_sample(model, inputs, reference="cpu")
        tol = 2e-3 if dtype == np.float16 else 1e-4
        compare_outputs(actual, expected, atol=tol, rtol=tol)

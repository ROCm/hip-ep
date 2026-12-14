#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for MatMul + row-bias Add and Gemm (hip.matmul bias).

A MatMul followed by an Add of a [N] row bias is fused into one hip.matmul
with a bias operand. Each test runs the fused graph on the EP and compares it
to the ORT CPU reference.

The Gemm tests cover the gemm -> matmul rewrite: a Gemm with a row bias, and
a Gemm without a C, which stays a gemm.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

# dtype -> (atol, rtol)
TOLERANCES = {
    np.float16: (1e-2, 1e-2),
    np.float32: (1e-4, 1e-3),
    np.float64: (1e-8, 1e-6),
}


def _matmul_add_model(dtype, x_shape, w_shape, bias_first=False):
    """Y = X @ W + bias (or bias + X @ W), W and bias constant."""
    tp = np_to_onnx_type(dtype)
    n = w_shape[-1]
    rng = np.random.default_rng(7)
    w = numpy_helper.from_array(rng.uniform(-0.5, 0.5, w_shape).astype(dtype), name="W")
    bias = numpy_helper.from_array(rng.uniform(-1, 1, [n]).astype(dtype), name="bias")
    X = helper.make_tensor_value_info("X", tp, x_shape)
    Y = helper.make_tensor_value_info("Y", tp, x_shape[:-1] + [n])
    add_inputs = ["bias", "M"] if bias_first else ["M", "bias"]
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["M"]),
        helper.make_node("Add", add_inputs, ["Y"]),
    ]
    return make_model_from_nodes(nodes, [X], [Y], initializers=[w, bias])


def _gemm_model(dtype, m, k, n, trans_b, with_bias):
    tp = np_to_onnx_type(dtype)
    rng = np.random.default_rng(11)
    w_shape = [n, k] if trans_b else [k, n]
    inits = [
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, w_shape).astype(dtype), name="W")
    ]
    inputs = ["X", "W"]
    if with_bias:
        inits.append(
            numpy_helper.from_array(rng.uniform(-1, 1, [n]).astype(dtype), name="C")
        )
        inputs.append("C")
    X = helper.make_tensor_value_info("X", tp, [m, k])
    Y = helper.make_tensor_value_info("Y", tp, [m, n])
    node = helper.make_node("Gemm", inputs, ["Y"], transB=int(trans_b))
    return make_model_from_nodes([node], [X], [Y], initializers=inits)


class TestMatMulBias:
    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
    @pytest.mark.parametrize(
        "x_shape,w_shape",
        [
            ([4, 16], [16, 8]),
            ([1, 196, 64], [64, 96]),  # rank-3 A folds its leading dims into M
            ([2, 5, 32], [32, 24]),
        ],
        ids=["rank2", "rank3_unit_batch", "rank3_batch"],
    )
    def test_matmul_row_bias(self, model_runner, dtype, x_shape, w_shape):
        """MatMul + Add(row bias) fused into one biased matmul."""
        model = _matmul_add_model(dtype, x_shape, w_shape)
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, x_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        atol, rtol = TOLERANCES[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
    def test_matmul_row_bias_first(self, model_runner, dtype):
        """The bias is the Add's first operand."""
        model = _matmul_add_model(dtype, [4, 16], [16, 8], bias_first=True)
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [4, 16]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        atol, rtol = TOLERANCES[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
    @pytest.mark.parametrize("trans_b", [False, True], ids=["b_kn", "b_nk"])
    def test_gemm_row_bias(self, model_runner, dtype, trans_b):
        """Gemm with a [N] C, rewritten to a biased matmul."""
        model = _gemm_model(dtype, 16, 32, 24, trans_b, with_bias=True)
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [16, 32]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        atol, rtol = TOLERANCES[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
    def test_gemm_f64(self, model_runner, with_bias):
        """f64 Gemm: with a C it becomes a biased matmul, without one it stays."""
        model = _gemm_model(np.float64, 8, 16, 12, False, with_bias)
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [8, 16]).astype(np.float64)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        atol, rtol = TOLERANCES[np.float64]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
    def test_gemm_no_bias(self, model_runner, dtype):
        """A Gemm without a C stays hip.gemm."""
        model = _gemm_model(dtype, 16, 32, 24, False, with_bias=False)
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [16, 32]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        atol, rtol = TOLERANCES[dtype]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

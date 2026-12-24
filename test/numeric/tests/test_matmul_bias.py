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

import ml_dtypes
import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

# dtype -> (atol, rtol)
TOLERANCES = {
    np.float16: (1e-2, 1e-2),
    np.float32: (1e-4, 1e-3),
    np.float64: (1e-8, 1e-6),
    ml_dtypes.bfloat16: (5e-2, 5e-2),
}

BF16 = ml_dtypes.bfloat16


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


def _bf16_constant(name, values):
    """bf16 initializer from raw bits, independent of onnx's ml_dtypes support."""
    values = values.astype(BF16)
    return helper.make_tensor(
        name,
        TensorProto.BFLOAT16,
        values.shape,
        values.view(np.uint16).tobytes(),
        raw=True,
    )


def _bf16_matmul_add_models(x_shape, w_shape):
    """(bf16 model, f32 reference model) of Y = X @ W + bias.

    ORT CPU has no bf16 MatMul. The reference runs the same bf16-rounded
    values in f32 and rounds the result to bf16, which is what the GPU's
    f32 accumulation produces up to the final rounding.
    """
    n = w_shape[-1]
    rng = np.random.default_rng(7)
    w = rng.uniform(-0.5, 0.5, w_shape).astype(BF16)
    bias = rng.uniform(-1, 1, [n]).astype(BF16)
    out_shape = x_shape[:-1] + [n]

    X = helper.make_tensor_value_info("X", TensorProto.BFLOAT16, x_shape)
    Y = helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, out_shape)
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["M"]),
        helper.make_node("Add", ["M", "bias"], ["Y"]),
    ]
    model = make_model_from_nodes(
        nodes,
        [X],
        [Y],
        initializers=[_bf16_constant("W", w), _bf16_constant("bias", bias)],
    )

    ref_nodes = [
        helper.make_node("Cast", ["X"], ["Xf"], to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["Xf", "W"], ["M"]),
        helper.make_node("Add", ["M", "bias"], ["Yf"]),
        helper.make_node("Cast", ["Yf"], ["Y"], to=TensorProto.BFLOAT16),
    ]
    ref = make_model_from_nodes(
        ref_nodes,
        [X],
        [Y],
        initializers=[
            numpy_helper.from_array(w.astype(np.float32), name="W"),
            numpy_helper.from_array(bias.astype(np.float32), name="bias"),
        ],
    )
    return model, ref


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
    @pytest.mark.parametrize(
        "dtype", [np.float16, np.float32, np.float64], ids=["f16", "f32", "f64"]
    )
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

    @pytest.mark.parametrize(
        "x_shape,w_shape",
        [([4, 16], [16, 8]), ([2, 5, 32], [32, 24])],
        ids=["rank2", "rank3"],
    )
    def test_matmul_row_bias_bf16(self, model_runner, x_shape, w_shape):
        """bf16 has no ORT CPU MatMul; compare against an f32 reference graph."""
        model, ref = _bf16_matmul_add_models(x_shape, w_shape)
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, x_shape).astype(BF16)
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=ref
        )
        atol, rtol = TOLERANCES[BF16]
        compare_outputs(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        "dtype", [np.float16, np.float32, np.float64], ids=["f16", "f32", "f64"]
    )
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

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""DequantizeLinear -> Gemm/MatMul -> QuantizeLinear, as QDQ models export a
quantized linear layer.

With HIPDNN_EP_ROCMLIR=1 the product runs as an integer matmul on the
quantized operands, scaled by a_scale * b_scale in f32, and the bias and the
quantize run in the same kernel. ORT CPU sums the dequantized f32 values, so
the two results may differ by one unit where the value rounds at a half.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_M, _K, _N = 48, 64, 32
_RNG = np.random.default_rng(11)


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _qdq_linear(x_dtype, x_zp, w_scale, gemm, bias=True):
    """gemm: Gemm with transB=1 and W [N, K]; otherwise MatMul with W [K, N]."""
    x_scale, b_scale, y_scale, y_zp = 0.0123, 0.00071, 0.0157, 128
    w_shape = (_N, _K) if gemm else (_K, _N)
    w = _RNG.integers(-127, 128, size=w_shape, dtype=np.int8)
    b = _RNG.integers(-127, 128, size=(_N,), dtype=np.int8)
    w_axis = {"axis": 0 if gemm else 1} if np.ndim(w_scale) else {}
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "xs", "xz"], ["xf"]),
        helper.make_node("DequantizeLinear", ["w", "ws", "wz"], ["wf"], **w_axis),
    ]
    if gemm and bias:
        nodes.append(helper.make_node("DequantizeLinear", ["b", "bs", "bz"], ["bf"]))
    if gemm:
        nodes.append(
            helper.make_node(
                "Gemm", ["xf", "wf"] + (["bf"] if bias else []), ["g"], transB=1
            )
        )
    else:
        nodes.append(helper.make_node("MatMul", ["xf", "wf"], ["g"]))
    nodes.append(helper.make_node("QuantizeLinear", ["g", "ys", "yz"], ["y"]))
    inits = [
        _scalar("xs", x_scale, np.float32),
        _scalar("xz", x_zp, x_dtype),
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(np.asarray(w_scale, dtype=np.float32), "ws"),
        numpy_helper.from_array(np.zeros(np.shape(w_scale), dtype=np.int8), "wz"),
        numpy_helper.from_array(b, "b"),
        _scalar("bs", b_scale, np.float32),
        _scalar("bz", 0, np.int8),
        _scalar("ys", y_scale, np.float32),
        _scalar("yz", y_zp, np.uint8),
    ]
    elem = TensorProto.UINT8 if x_dtype == np.uint8 else TensorProto.INT8
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", elem, [_M, _K])],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, [_M, _N])],
        initializers=inits,
        opset=13,
    )


_BATCH, _HEADS, _SEQ, _DEPTH = 2, 4, 16, 32


def _qdq_batched():
    """Attention-like matmul of two int8 activations, [B, H, S, D] x [B, H, D, S]."""
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "xs", "xz"], ["xf"]),
        helper.make_node("DequantizeLinear", ["y", "ys", "yz"], ["yf"]),
        helper.make_node("MatMul", ["xf", "yf"], ["g"]),
        helper.make_node("QuantizeLinear", ["g", "os", "oz"], ["o"]),
    ]
    inits = [
        _scalar("xs", 0.0123, np.float32),
        _scalar("xz", 0, np.int8),
        _scalar("ys", 0.0097, np.float32),
        _scalar("yz", 0, np.int8),
        _scalar("os", 0.21, np.float32),
        _scalar("oz", 0, np.int8),
    ]
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info(
                "x", TensorProto.INT8, [_BATCH, _HEADS, _SEQ, _DEPTH]
            ),
            helper.make_tensor_value_info(
                "y", TensorProto.INT8, [_BATCH, _HEADS, _DEPTH, _SEQ]
            ),
        ],
        [
            helper.make_tensor_value_info(
                "o", TensorProto.INT8, [_BATCH, _HEADS, _SEQ, _SEQ]
            )
        ],
        initializers=inits,
        opset=13,
    )


def _input(dtype):
    info = np.iinfo(dtype)
    return _RNG.integers(info.min, info.max + 1, size=(_M, _K), dtype=dtype)


class TestQdqMatMul:
    def test_gemm_bias_i8(self, model_runner):
        """The linear layer of a ViT: Gemm transB with an int8 bias."""
        model = _qdq_linear(np.int8, 0, 0.0041, gemm=True)
        actual, expected = model_runner.run_sample(model, [_input(np.int8)])
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_gemm_per_column(self, model_runner):
        scales = np.linspace(0.002, 0.006, _N, dtype=np.float32)
        model = _qdq_linear(np.int8, 0, scales, gemm=True)
        actual, expected = model_runner.run_sample(model, [_input(np.int8)])
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_matmul_u8(self, model_runner):
        model = _qdq_linear(np.uint8, 128, 0.0041, gemm=False)
        actual, expected = model_runner.run_sample(model, [_input(np.uint8)])
        compare_outputs(actual, expected, atol=1, rtol=0)

    @pytest.mark.parametrize("gemm", [False, True], ids=["matmul", "gemm"])
    def test_i8_zero_point(self, model_runner, gemm):
        """A nonzero input zero point needs the column-sum correction."""
        model = _qdq_linear(np.int8, -5, 0.0041, gemm=gemm, bias=False)
        actual, expected = model_runner.run_sample(model, [_input(np.int8)])
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_batched_activations(self, model_runner):
        """The attention matmuls: rank 4, both operands int8 activations."""
        model = _qdq_batched()
        x = _RNG.integers(-128, 128, size=(_BATCH, _HEADS, _SEQ, _DEPTH), dtype=np.int8)
        y = _RNG.integers(-128, 128, size=(_BATCH, _HEADS, _DEPTH, _SEQ), dtype=np.int8)
        actual, expected = model_runner.run_sample(model, [x, y])
        compare_outputs(actual, expected, atol=1, rtol=0)

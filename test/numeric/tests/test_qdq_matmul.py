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
from framework.rocmlir import RocMlirFusion, rocmlir_path_active

_M, _K, _N = 48, 64, 32
# Default importer inline-initializer limit (XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD).
_INLINE_LIMIT_BYTES = 127
_QUANT_MATMUL_OP = "hip.quant_matmul"
_RNG = np.random.default_rng(11)


def _scalar(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def _qdq_linear(
    x_dtype,
    x_zp,
    w_scale,
    gemm,
    bias=True,
    *,
    m=_M,
    k=_K,
    n=_N,
    f32_bias=None,
):
    """gemm: Gemm with transB=1 and W [N, K]; otherwise MatMul with W [K, N]."""
    x_scale, b_scale, y_scale, y_zp = 0.0123, 0.00071, 0.0157, 128
    w_shape = (n, k) if gemm else (k, n)
    w = _RNG.integers(-127, 128, size=w_shape, dtype=np.int8)
    w_axis = {"axis": 0 if gemm else 1} if np.ndim(w_scale) else {}
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "xs", "xz"], ["xf"]),
        helper.make_node("DequantizeLinear", ["w", "ws", "wz"], ["wf"], **w_axis),
    ]
    inits = [
        _scalar("xs", x_scale, np.float32),
        _scalar("xz", x_zp, x_dtype),
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(np.asarray(w_scale, dtype=np.float32), "ws"),
        numpy_helper.from_array(np.zeros(np.shape(w_scale), dtype=np.int8), "wz"),
        _scalar("ys", y_scale, np.float32),
        _scalar("yz", y_zp, np.uint8),
    ]
    if gemm and f32_bias is not None:
        inits.append(
            numpy_helper.from_array(np.asarray(f32_bias, dtype=np.float32), "bf")
        )
        gemm_inputs = ["xf", "wf", "bf"]
    elif gemm and bias:
        b = _RNG.integers(-127, 128, size=(n,), dtype=np.int8)
        nodes.append(helper.make_node("DequantizeLinear", ["b", "bs", "bz"], ["bf"]))
        inits.extend(
            [
                numpy_helper.from_array(b, "b"),
                _scalar("bs", b_scale, np.float32),
                _scalar("bz", 0, np.int8),
            ]
        )
        gemm_inputs = ["xf", "wf", "bf"]
    else:
        gemm_inputs = ["xf", "wf"]
    if gemm:
        nodes.append(helper.make_node("Gemm", gemm_inputs, ["g"], transB=1))
    else:
        nodes.append(helper.make_node("MatMul", ["xf", "wf"], ["g"]))
    nodes.append(helper.make_node("QuantizeLinear", ["g", "ys", "yz"], ["y"]))
    elem = TensorProto.UINT8 if x_dtype == np.uint8 else TensorProto.INT8
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", elem, [m, k])],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, [m, n])],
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


def _input(dtype, m=_M, k=_K):
    info = np.iinfo(dtype)
    return _RNG.integers(info.min, info.max + 1, size=(m, k), dtype=dtype)


@pytest.fixture
def quant_matmul_fusion(request, rocmlir_flow, monkeypatch, tmp_path):
    """Force the rocMLIR flow on and point it at a fresh fusion report."""
    if not rocmlir_path_active(
        request.config.getoption("--ep-dll"),
        request.config.getoption("--ep-option"),
    ):
        pytest.skip("rocMLIR is disabled by --ep-option rocmlir")
    return RocMlirFusion(True, monkeypatch, tmp_path)


def _assert_quant_matmul(fusion: RocMlirFusion, expected: bool = True) -> None:
    """Assert that each compile ran one hip.quant_matmul kernel (or none)
    with no rocMLIR compilation fallback."""
    for compiled in fusion.compiles():
        kernels = compiled.kernels_anchored_on(_QUANT_MATMUL_OP)
        on_host = compiled.host_ops.get(_QUANT_MATMUL_OP, 0)
        assert not compiled.fallbacks, (
            f"rocMLIR failed to compile a kernel: {compiled.fallbacks}"
        )
        if expected:
            assert len(kernels) == 1 and on_host == 0, (
                f"expected one rocMLIR {_QUANT_MATMUL_OP} kernel and no "
                f"{_QUANT_MATMUL_OP} on the host; the fusion report shows "
                f"{len(kernels)} kernel(s) and {on_host} host op(s)"
            )
            assert kernels[0]["ops"].get(_QUANT_MATMUL_OP) == 1
        else:
            assert not kernels and on_host == 0, (
                f"expected no {_QUANT_MATMUL_OP}; the fusion report shows "
                f"{len(kernels)} kernel(s) and {on_host} host op(s)"
            )


class TestQdqMatMul:
    def test_gemm_bias_i8(self, model_runner, quant_matmul_fusion):
        """The linear layer of a ViT: Gemm transB with an int8 bias."""
        model = _qdq_linear(np.int8, 0, 0.0041, gemm=True)
        quant_matmul_fusion.start()
        actual, expected = model_runner.run_sample(model, [_input(np.int8)])
        _assert_quant_matmul(quant_matmul_fusion, expected=True)
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_gemm_per_column(self, model_runner, quant_matmul_fusion):
        # 16 f32 scales (64 B) stay within the default 127 B inline limit so
        # the planner reads the per-column scales directly.
        n = 16
        scales = np.linspace(0.002, 0.006, n, dtype=np.float32)
        assert scales.nbytes <= _INLINE_LIMIT_BYTES
        model = _qdq_linear(np.int8, 0, scales, gemm=True, n=n)
        quant_matmul_fusion.start()
        actual, expected = model_runner.run_sample(model, [_input(np.int8)])
        _assert_quant_matmul(quant_matmul_fusion, expected=True)
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_matmul_u8(self, model_runner, quant_matmul_fusion):
        model = _qdq_linear(np.uint8, 128, 0.0041, gemm=False)
        quant_matmul_fusion.start()
        actual, expected = model_runner.run_sample(model, [_input(np.uint8)])
        _assert_quant_matmul(quant_matmul_fusion, expected=True)
        compare_outputs(actual, expected, atol=1, rtol=0)

    @pytest.mark.parametrize("gemm", [False, True], ids=["matmul", "gemm"])
    def test_i8_zero_point(self, model_runner, quant_matmul_fusion, gemm):
        """A nonzero input zero point needs the column-sum correction."""
        # 12 x 8 i8 weights (96 B) stay within the default 127 B inline limit
        # so the planner can compute the per-column zero-point correction.
        k, n = 12, 8
        assert k * n <= _INLINE_LIMIT_BYTES
        model = _qdq_linear(np.int8, -5, 0.0041, gemm=gemm, bias=False, k=k, n=n)
        quant_matmul_fusion.start()
        actual, expected = model_runner.run_sample(model, [_input(np.int8, k=k)])
        _assert_quant_matmul(quant_matmul_fusion, expected=True)
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_batched_activations(self, model_runner, quant_matmul_fusion):
        """The attention matmuls: rank 4, both operands int8 activations."""
        model = _qdq_batched()
        x = _RNG.integers(-128, 128, size=(_BATCH, _HEADS, _SEQ, _DEPTH), dtype=np.int8)
        y = _RNG.integers(-128, 128, size=(_BATCH, _HEADS, _DEPTH, _SEQ), dtype=np.int8)
        quant_matmul_fusion.start()
        actual, expected = model_runner.run_sample(model, [x, y])
        _assert_quant_matmul(quant_matmul_fusion, expected=True)
        compare_outputs(actual, expected, atol=1, rtol=0)

    def test_gemm_row_bias_stays_float(self, model_runner, quant_matmul_fusion):
        """A [M, 1] row bias with M == N must stay on the float Gemm path."""
        row_bias = np.array([[0.5], [-0.5]], dtype=np.float32)
        model = _qdq_linear(
            np.int8,
            0,
            0.0041,
            gemm=True,
            m=2,
            k=8,
            n=2,
            f32_bias=row_bias,
        )
        quant_matmul_fusion.start()
        actual, expected = model_runner.run_sample(model, [_input(np.int8, m=2, k=8)])
        _assert_quant_matmul(quant_matmul_fusion, expected=False)
        compare_outputs(actual, expected, atol=1, rtol=0)

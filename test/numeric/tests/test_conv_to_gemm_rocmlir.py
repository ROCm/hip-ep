#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Convs that are GEMMs, rewritten before the rocMLIR kernels are outlined.

hip-conv-to-gemm runs in the rocMLIR head, ahead of hip-fuse-rocmlir-anchor
(lib/Dialect/Hip/Transforms/ConvToGemm.cpp), so the conv reaches rocMLIR as a
gemm kernel instead of a convolution kernel. The fusion report shows which of
the two was dispatched; the output is compared with ONNX Runtime's CPU EP.

- A patch embedding (stride == kernel, no padding), f32 and f16, with and
  without a bias and with a batch of 2.
- A convolution of overlapping windows stays a convolution kernel.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(7)


def _conv_model(dtype, x_shape, w_shape, stride, bias):
    tp = np_to_onnx_type(dtype)
    n, _, h, w = x_shape
    m, _, kh, kw = w_shape
    inits = [
        numpy_helper.from_array(_RNG.uniform(-0.3, 0.3, w_shape).astype(dtype), "W")
    ]
    inputs = ["X", "W"]
    if bias:
        inits.append(
            numpy_helper.from_array(_RNG.uniform(-0.5, 0.5, [m]).astype(dtype), "B")
        )
        inputs.append("B")
    node = helper.make_node(
        "Conv", inputs, ["Y"], kernel_shape=[kh, kw], strides=[stride, stride]
    )
    out = [n, m, (h - kh) // stride + 1, (w - kw) // stride + 1]
    return make_model_from_nodes(
        [node],
        [helper.make_tensor_value_info("X", tp, x_shape)],
        [helper.make_tensor_value_info("Y", tp, out)],
        initializers=inits,
        opset=13,
    )


def _kernel_ops(session):
    ops = set()
    for r in session.records:
        if r.get("kind") == "kernel":
            ops.update(r.get("ops", {}))
    return ops


def _check(rocmlir_session, dtype, model, x_shape, expect_gemm):
    x = _RNG.uniform(-1.0, 1.0, x_shape).astype(dtype)
    actual, expected = rocmlir_session.run_sample(model, [x])
    tol = 1e-4 if dtype == np.float32 else 3e-2
    compare_outputs(actual, expected, atol=tol, rtol=tol)
    ops = _kernel_ops(rocmlir_session)
    print("rocMLIR kernel ops:", sorted(ops))
    has_gemm = any("gemm" in op for op in ops)
    has_conv = any("conv" in op for op in ops)
    assert has_gemm == expect_gemm and has_conv != expect_gemm, ops


class TestConvToGemm:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("n", [1, 2])
    def test_patch_embed(self, rocmlir_session, dtype, bias, n):
        x_shape = [n, 3, 64, 64]
        model = _conv_model(dtype, x_shape, [32, 3, 8, 8], 8, bias)
        _check(rocmlir_session, dtype, model, x_shape, expect_gemm=True)

    def test_overlapping_windows_stay_conv(self, rocmlir_session):
        x_shape = [1, 3, 32, 32]
        model = _conv_model(np.float32, x_shape, [8, 3, 4, 4], 2, True)
        _check(rocmlir_session, np.float32, model, x_shape, expect_gemm=False)

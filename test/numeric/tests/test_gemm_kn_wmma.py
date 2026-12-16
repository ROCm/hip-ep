#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric coverage for the Gemm / MatMul problems hip_gemm_kn_wmma_f16 runs.

The SD1.5 attention projections: Gemm with a bias at [8192, 320] x [320, 320]
and [2048, 640] x [640, 640], and MatMul of the batched activation against a
shared weight at [2, 4096, 320] x [320, 320] and [2, 1024, 640] x [640, 640].
On gfx1151 these take the WMMA kernel; elsewhere, and for the neighbouring
shapes below, hipBLASLt.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _gemm_model(m, k, n, trans_b=False):
    rng = np.random.default_rng(11)
    w_shape = [n, k] if trans_b else [k, n]
    w = numpy_helper.from_array(
        (rng.standard_normal(w_shape) / np.sqrt(k)).astype(np.float16), name="W"
    )
    b = numpy_helper.from_array(
        (rng.standard_normal([n]) * 0.1).astype(np.float16), name="B"
    )
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [m, k])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [m, n])
    node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=int(trans_b))
    return make_model_from_nodes([node], [x], [y], initializers=[w, b])


def _matmul_model(batch, m, k, n):
    rng = np.random.default_rng(13)
    w = numpy_helper.from_array(
        (rng.standard_normal([k, n]) / np.sqrt(k)).astype(np.float16), name="W"
    )
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [batch, m, k])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [batch, m, n])
    node = helper.make_node("MatMul", ["X", "W"], ["Y"])
    return make_model_from_nodes([node], [x], [y], initializers=[w])


class TestGemmKnWmma:
    @pytest.mark.parametrize(
        "m,k,n,trans_b",
        [
            pytest.param(8192, 320, 320, False, id="wmma-8192x320x320"),
            pytest.param(2048, 640, 640, False, id="wmma-2048x640x640"),
            # Not measured points: hipBLASLt.
            pytest.param(2100, 640, 640, False, id="blas-unmeasured-m"),
            pytest.param(8192, 320, 320, True, id="blas-transposed-weight"),
        ],
    )
    def test_gemm(self, model_runner, m, k, n, trans_b):
        model = _gemm_model(m, k, n, trans_b)
        x = np.random.default_rng(7).standard_normal([m, k]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2)

    @pytest.mark.parametrize(
        "batch,m,k,n",
        [
            pytest.param(2, 4096, 320, 320, id="wmma-2x4096x320x320"),
            pytest.param(2, 1024, 640, 640, id="wmma-2x1024x640x640"),
            pytest.param(1, 8192, 320, 320, id="wmma-1x8192x320x320"),
            pytest.param(2, 1000, 640, 640, id="blas-unmeasured-m"),
        ],
    )
    def test_matmul_shared_weight(self, model_runner, batch, m, k, n):
        model = _matmul_model(batch, m, k, n)
        x = np.random.default_rng(9).standard_normal([batch, m, k]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2)

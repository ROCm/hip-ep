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
- A 1x1 f32 convolution with a constant filter (a GEMM against the filter
  stored as [C, M]): stride 1 and 2, with and without a bias, with a Relu after
  it (when the filters are readable, see below), on shapes where the filter is
  not dwarfed by the activations. A batch of 2, an f16 1x1 and an
  activation-bound 1x1 stay convolution kernels.
- A convolution of overlapping windows stays a convolution kernel.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type
from framework.rocmlir import RocMlirFusion, rocmlir_path_active

_RNG = np.random.default_rng(7)


def _inline_threshold_bytes(config) -> int:
    """The importer's inline-initializer threshold, in bytes (127 by default)."""
    for option in config.getoption("--ep-option"):
        key, sep, value = option.partition("=")
        if sep and key.strip() == "XLNX_model_clone_external_data_threshold":
            return int(value)
    return int(os.environ.get("XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD") or "127")


class _RocMlirSession:
    """The sample outputs of a run on the rocMLIR path and its kernel records."""

    def __init__(self, model_runner, fusion, inline_threshold_bytes: int):
        self._runner = model_runner
        self._fusion = fusion
        self.inline_threshold_bytes = inline_threshold_bytes
        self.records = []

    def filter_is_inline(self, w_shape, dtype) -> bool:
        """Whether the importer keeps a filter of this shape and dtype inline."""
        nbytes = int(np.prod(w_shape)) * np.dtype(dtype).itemsize
        return nbytes <= self.inline_threshold_bytes

    def run_sample(self, model, feeds):
        self._fusion.start()
        result = self._runner.run_sample(model, feeds)
        compiles = self._fusion.compiles()
        for compiled in compiles:
            assert not compiled.fallbacks, (
                f"unexpected rocMLIR fallbacks: {compiled.fallbacks}"
            )
        self.records = [kernel for compiled in compiles for kernel in compiled.kernels]
        return result


@pytest.fixture
def rocmlir_session(model_runner, monkeypatch, request, tmp_path):
    """A session with the rocMLIR path on; skipped when the EP cannot run it."""
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    if not rocmlir_path_active(
        request.config.getoption("--ep-dll"), request.config.getoption("--ep-option")
    ):
        pytest.skip("the EP was built without ENABLE_ROCMLIRTRITON or has rocmlir off")
    return _RocMlirSession(
        model_runner,
        RocMlirFusion(True, monkeypatch, tmp_path),
        _inline_threshold_bytes(request.config),
    )


def _conv_model(dtype, x_shape, w_shape, stride, bias, relu=False):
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
    nodes = [
        helper.make_node(
            "Conv",
            inputs,
            ["T" if relu else "Y"],
            kernel_shape=[kh, kw],
            strides=[stride, stride],
        )
    ]
    if relu:
        nodes.append(helper.make_node("Relu", ["T"], ["Y"]))
    out = [n, m, (h - kh) // stride + 1, (w - kw) // stride + 1]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", tp, x_shape)],
        [helper.make_tensor_value_info("Y", tp, out)],
        initializers=inits,
        opset=13,
    )


def _kernel_ops(session):
    ops = set()
    for r in session.records:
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

    @pytest.mark.parametrize(
        "channels,spatial",
        [
            pytest.param(5, 3, id="small_inline"),
            pytest.param(256, 6, id="large"),
        ],
    )
    @pytest.mark.parametrize("stride", [1, 2])
    @pytest.mark.parametrize("bias,relu", [(True, False), (False, False), (True, True)])
    @pytest.mark.parametrize("n", [1, 2])
    def test_pointwise_f32(
        self, rocmlir_session, channels, spatial, stride, bias, relu, n
    ):
        x_shape = [n, channels, spatial, spatial]
        w_shape = [channels, channels, 1, 1]
        model = _conv_model(np.float32, x_shape, w_shape, stride, bias, relu)
        # The 1x1 rewrite pre-transposes the filter, so it must read the
        # constant at compile time. The importer moves anything larger than the
        # inline threshold (127 bytes by default, overridden by the
        # XLNX_model_clone_external_data_threshold EP option or
        # XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD env var) out of reach.
        # The 5x5 f32 filter (100 bytes) stays inline at the default threshold
        # (and satisfies P * (C + M) <= 4 * M * C for both stride 1 and 2), so
        # the default run exercises the pointwise rewrite; the 256x256 filter
        # (262144 bytes) covers large filters and threshold-gated runs.
        _check(
            rocmlir_session,
            np.float32,
            model,
            x_shape,
            expect_gemm=rocmlir_session.filter_is_inline(w_shape, np.float32)
            and n == 1,
        )

    def test_pointwise_activation_bound_stays_conv(self, rocmlir_session):
        x_shape = [1, 8, 40, 40]
        model = _conv_model(np.float32, x_shape, [8, 8, 1, 1], 1, True)
        _check(rocmlir_session, np.float32, model, x_shape, expect_gemm=False)

    def test_pointwise_f16_stays_conv(self, rocmlir_session):
        x_shape = [1, 64, 8, 8]
        model = _conv_model(np.float16, x_shape, [64, 64, 1, 1], 1, True)
        _check(rocmlir_session, np.float16, model, x_shape, expect_gemm=False)

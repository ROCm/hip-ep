#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Channels-last MaxPool (Transpose -> MaxPool -> Transpose) with rocMLIR forced on.

hip-rocmlir-max-pool-as-views spells a pool whose window tiles the input as
unit-stride views of the channels-last input and the pool's reduction over
them, which the rocMLIR fusion runs in one kernel, so neither transpose nor
the pool runs on its own. The reference is ONNX Runtime's CPU EP running the
original ops; for NaN and infinite inputs it is hip.pool's own reduction.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
# CompilerDriver.cpp emits it from the rocMLIR arm; a build without that
# arm ignores HIPDNN_EP_ROCMLIR and would pass on the pool kernel.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}


def _make_model(x_shape, kernel, sliced, consumer, dtype, seed):
    """[Slice ->] Transpose -> MaxPool -> Transpose [-> MatMul]."""
    rng = np.random.default_rng(seed)
    onnx_type = _ONNX_TYPE[dtype]
    n, h, w, c = x_shape
    inits, nodes = [], []
    src = "X"
    in_shape = list(x_shape)
    if sliced:
        # The first half of the channels, as a query sliced from a fused QKV.
        in_shape[3] = 2 * c
        inits += [
            helper.make_tensor("starts", TensorProto.INT64, [1], [0]),
            helper.make_tensor("ends", TensorProto.INT64, [1], [c]),
            helper.make_tensor("axes", TensorProto.INT64, [1], [3]),
        ]
        nodes.append(helper.make_node("Slice", ["X", "starts", "ends", "axes"], ["S"]))
        src = "S"
    nodes += [
        helper.make_node("Transpose", [src], ["T"], perm=[0, 3, 1, 2]),
        helper.make_node(
            "MaxPool", ["T"], ["P"], kernel_shape=kernel, strides=kernel
        ),
        helper.make_node("Transpose", ["P"], ["Q"], perm=[0, 2, 3, 1]),
    ]
    y_shape = [n, h // kernel[0], w // kernel[1], c]
    if consumer == "matmul":
        wt = rng.uniform(-0.5, 0.5, [c, 16]).astype(dtype)
        inits.append(helper.make_tensor("W", onnx_type, wt.shape, wt.ravel()))
        nodes.append(helper.make_node("MatMul", ["Q", "W"], ["Y"]))
        y_shape[-1] = 16
    else:
        nodes[-1].output[0] = "Y"
    x_info = helper.make_tensor_value_info("X", onnx_type, in_shape)
    y_info = helper.make_tensor_value_info("Y", onnx_type, y_shape)
    return make_model_from_nodes(nodes, [x_info], [y_info], initializers=inits), in_shape


def _dll_contains(path: Path, needle: bytes) -> bool:
    if not path.is_file():
        return False
    overlap = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                return False
            if needle in overlap + chunk:
                return True
            overlap = chunk[1 - len(needle) :]


def _require_rocmlir_build(request) -> None:
    dll = request.config.getoption("--ep-dll")
    if not dll or not _dll_contains(Path(dll), _ROCMLIR_BUILD_MARKER):
        pytest.skip(
            "EP was built without ENABLE_ROCMLIRTRITON; "
            "HIPDNN_EP_ROCMLIR would not run the pool rewrite"
        )


def _assert_pool_absorbed(dump_dir: Path) -> None:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail(
            "HIPDNN_EP_IR_DUMP_PATH produced no IR, so the pool rewrite was not confirmed"
        )
    ir = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in dumps)
    # The tail dump starts after rocMLIR fusion: the reduction runs in a
    # kernel, and no pool or transpose is left on the host.
    if "hip.rocmlir" not in ir:
        pytest.fail("no rocMLIR kernel ran, so the pool rewrite was not exercised")
    for op in ("hip.pool", "wrap_pool", "hip.transpose", "wrap_transpose"):
        if op in ir:
            pytest.fail(f"compiled IR still contains {op}")


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize(
    "x_shape,kernel,sliced,consumer",
    [
        # A window-partitioned query: windows as batch, sliced from QKV.
        ([64, 8, 8, 32], [2, 2], True, "matmul"),
        # A full feature map, pooled on its own.
        ([1, 32, 32, 48], [2, 2], False, "none"),
        # A non-square window.
        ([2, 6, 8, 16], [3, 2], False, "matmul"),
    ],
    ids=["sliced_query_matmul", "feature_map", "window_3x2_matmul"],
)
def test_max_pool_as_views_rocmlir(
    model_runner, monkeypatch, request, x_shape, kernel, sliced, consumer, dtype
):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="max-pool-views-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model, in_shape = _make_model(x_shape, kernel, sliced, consumer, dtype, seed=7)
        x = np.random.default_rng(3).uniform(-1, 1, in_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        _assert_pool_absorbed(Path(dump_dir))
    assert np.isfinite(actual[0]).all()
    tol = 2e-2 if dtype == np.float16 else 1e-4
    compare_outputs(actual, expected, atol=tol, rtol=tol)


def _pool_reference(x, kernel, dtype):
    """hip.pool's max: a NaN is skipped, and the running value starts at -FLT_MAX."""
    n, h, w, c = x.shape
    kh, kw = kernel
    windows = x.astype(np.float32).reshape(n, h // kh, kh, w // kw, kw, c)
    seed = np.float32(-np.finfo(np.float32).max)
    best = np.fmax.reduce(windows, axis=(2, 4), initial=seed)
    # -FLT_MAX is stored as -inf in f16.
    with np.errstate(over="ignore"):
        return best.astype(dtype)


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
def test_max_pool_as_views_rocmlir_nonfinite(model_runner, monkeypatch, request, dtype):
    """The rewrite keeps hip.pool's result for NaN and infinite elements.

    ONNX Runtime's CPU MaxPool is not the reference here: what it returns for
    a window that holds a NaN depends on where the NaN sits.
    """
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    x_shape, kernel = [1, 8, 8, 16], [2, 2]
    nan, inf = np.nan, np.inf
    # The window at the top left of one channel each, in row-major order.
    windows = [
        [nan, 1, 2, 3],
        [1, 2, 3, nan],
        [nan, nan, nan, nan],
        [-inf, -inf, -inf, -inf],
        [-inf, nan, nan, -inf],
        [nan, -inf, -4, nan],
        [inf, nan, 0, 1],
    ]
    with tempfile.TemporaryDirectory(prefix="max-pool-views-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model, in_shape = _make_model(x_shape, kernel, False, "none", dtype, seed=7)
        x = np.random.default_rng(3).uniform(-1, 1, in_shape).astype(dtype)
        for channel, window in enumerate(windows):
            x[0, 0:2, 0:2, channel] = np.reshape(window, (2, 2))
        actual, _ = model_runner.run_sample(model, [x])
        _assert_pool_absorbed(Path(dump_dir))
    np.testing.assert_array_equal(actual[0], _pool_reference(x, kernel, dtype))

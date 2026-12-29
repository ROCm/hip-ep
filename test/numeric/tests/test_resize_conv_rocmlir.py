#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Nearest integer upsample feeding a convolution, with rocMLIR forced on.

hip-fuse-rocmlir-anchor absorbs the resize into the rocMLIR convolution as an
expand_shape -> hip.expand -> collapse_shape view, so no resize kernel runs.
The reference is ONNX Runtime's CPU EP running the unfused Resize then Conv.
The 3D case builds a rank-8 view and the 2D case a rank-6 view.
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
# arm ignores HIPDNN_EP_ROCMLIR and would pass on the ordinary kernels.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"


def _make_resize_conv_model(
    in_shape: list[int],
    spatial_scale: int,
    out_channels: int,
    nearest_mode: str,
    use_sizes: bool,
    seed: int,
):
    rng = np.random.default_rng(seed)
    spatial = len(in_shape) - 2
    up_shape = in_shape[:2] + [d * spatial_scale for d in in_shape[2:]]
    kernel = [3] * spatial
    w = rng.uniform(-0.5, 0.5, [out_channels, in_shape[1], *kernel])
    b = rng.uniform(-0.5, 0.5, [out_channels])
    w_init = helper.make_tensor(
        "W", TensorProto.FLOAT16, w.shape, w.astype(np.float16).ravel()
    )
    b_init = helper.make_tensor(
        "B", TensorProto.FLOAT16, b.shape, b.astype(np.float16).ravel()
    )

    if use_sizes:
        resize_init = helper.make_tensor(
            "sizes", TensorProto.INT64, [len(up_shape)], up_shape
        )
        resize_inputs = ["X", "", "", "sizes"]
    else:
        scales = [1.0, 1.0] + [float(spatial_scale)] * spatial
        resize_init = helper.make_tensor(
            "scales", TensorProto.FLOAT, [len(scales)], scales
        )
        resize_inputs = ["X", "", "scales"]

    resize = helper.make_node(
        "Resize",
        resize_inputs,
        ["U"],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode=nearest_mode,
    )
    conv = helper.make_node(
        "Conv",
        ["U", "W", "B"],
        ["Y"],
        kernel_shape=kernel,
        pads=[1] * (2 * spatial),
        strides=[1] * spatial,
    )
    out_shape = [in_shape[0], out_channels, *up_shape[2:]]
    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT16, in_shape)
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, out_shape)
    return make_model_from_nodes(
        [resize, conv],
        [x_info],
        [y_info],
        initializers=[resize_init, w_init, b_init],
        opset=13,
    )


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
            "HIPDNN_EP_ROCMLIR would not run the absorb rewrite"
        )


def _assert_resize_absorbed(dump_dir: Path) -> None:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail(
            "HIPDNN_EP_IR_DUMP_PATH produced no IR, so the rocMLIR rewrite was not confirmed"
        )
    ir = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in dumps)
    # The tail dump starts after rocMLIR fusion. An absorbed upsample is a
    # hip.rocmlir dispatch (later wrap_rocmlir) and no resize op. With the
    # channels-last layout a Winograd conv reads the upsample's source in
    # place (hip.winograd_conv, later wrap_winograd_conv): no resize op either.
    kernels = ("hip.rocmlir", "wrap_rocmlir", "hip.winograd_conv", "wrap_winograd_conv")
    if not any(kernel in ir for kernel in kernels):
        pytest.fail(
            "compiled IR never dispatched rocMLIR, so the upsample absorb was not exercised"
        )
    if "hip.resize" in ir or "wrap_resize" in ir:
        pytest.fail(
            "compiled IR still contains a resize, so the upsample was not absorbed"
        )


@pytest.mark.parametrize(
    "in_shape,spatial_scale,nearest_mode,use_sizes",
    [
        # 2D, floor, explicit scales: rank-6 view.
        ([1, 8, 16, 16], 2, "floor", False),
        # 2D, round_prefer_floor at scale 2 agrees with floor on every sample.
        ([1, 8, 16, 16], 2, "round_prefer_floor", True),
        # 2D, scale 4 with floor.
        ([1, 4, 8, 8], 4, "floor", True),
        # 3D: rank-8 view.
        ([1, 4, 4, 8, 8], 2, "floor", False),
    ],
    ids=["2d_x2_floor", "2d_x2_round_prefer_floor", "2d_x4_floor", "3d_x2_floor"],
)
def test_nearest_upsample_conv_rocmlir(
    model_runner,
    monkeypatch,
    request,
    in_shape,
    spatial_scale,
    nearest_mode,
    use_sizes,
):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="resize-conv-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_resize_conv_model(
            in_shape,
            spatial_scale,
            out_channels=8,
            nearest_mode=nearest_mode,
            use_sizes=use_sizes,
            seed=11,
        )
        x = np.random.default_rng(5).uniform(-1, 1, in_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        _assert_resize_absorbed(Path(dump_dir))
    assert np.isfinite(actual[0]).all()
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)


def _make_conv_add_upsample_model(
    in_shape: list[int], coarse_channels: int, out_channels: int, seed: int
):
    """Conv(X) + Resize(P, 2x): the lateral and top-down paths of a feature
    pyramid level. P has half the spatial extent of X."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-0.5, 0.5, [out_channels, in_shape[1], 1, 1])
    w_init = helper.make_tensor(
        "W", TensorProto.FLOAT16, w.shape, w.astype(np.float16).ravel()
    )
    coarse_shape = [in_shape[0], coarse_channels] + [d // 2 for d in in_shape[2:]]
    scales = [1.0, 1.0, 2.0, 2.0]
    scales_init = helper.make_tensor("scales", TensorProto.FLOAT, [4], scales)
    nodes = [
        helper.make_node("Conv", ["X", "W"], ["L"]),
        helper.make_node(
            "Resize",
            ["P", "", "scales"],
            ["U"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node("Add", ["L", "U"], ["Y"]),
    ]
    out_shape = [in_shape[0], out_channels] + in_shape[2:]
    inputs = [
        helper.make_tensor_value_info("X", TensorProto.FLOAT16, in_shape),
        helper.make_tensor_value_info("P", TensorProto.FLOAT16, coarse_shape),
    ]
    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, out_shape)]
    model = make_model_from_nodes(
        nodes, inputs, outputs, initializers=[w_init, scales_init]
    )
    return model, coarse_shape


@pytest.mark.parametrize(
    "in_shape,channels",
    [
        ([1, 16, 16, 16], 8),
        ([2, 32, 20, 12], 16),
    ],
    ids=["16x16", "batch2_20x12"],
)
def test_nearest_upsample_in_epilogue_rocmlir(
    model_runner, monkeypatch, request, in_shape, channels
):
    """The upsampled tensor is read by the convolution's epilogue Add, so the
    kernel reads the coarse tensor and no resize kernel runs."""
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="resize-epilogue-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model, coarse_shape = _make_conv_add_upsample_model(
            in_shape, channels, channels, seed=11
        )
        rng = np.random.default_rng(12)
        x = rng.uniform(-1, 1, in_shape).astype(np.float16)
        p = rng.uniform(-1, 1, coarse_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x, p])
        _assert_resize_absorbed(Path(dump_dir))
    assert np.isfinite(actual[0]).all()
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)


_NP_DTYPE = {TensorProto.FLOAT16: np.float16, TensorProto.FLOAT: np.float32}


def _make_resize_view_conv_model(
    in_shape: list[int],
    spatial_scale: int,
    nearest_mode: str,
    crop_axis: int,
    crop_step: int,
    transpose: bool,
    elem_type: int,
    seed: int,
):
    """Resize(nearest) -> Slice(crop_axis) [-> Transpose] -> Conv.

    crop_axis is 2 (rows) or 3 (columns). The slice starts at 1 and stops one
    element short of the end of the upsampled axis, an odd-offset crop of the
    repeated pixels. crop_step > 1 makes it a strided slice, which is not an
    input view.
    """
    rng = np.random.default_rng(seed)
    n, c, h, w = in_shape
    up = [n, c, h * spatial_scale, w * spatial_scale]
    starts = [0, 0, 0, 0]
    ends = list(up)
    steps = [1, 1, 1, 1]
    starts[crop_axis] = 1
    ends[crop_axis] = up[crop_axis] - 1
    steps[crop_axis] = crop_step
    cropped = list(up)
    cropped[crop_axis] = len(range(starts[crop_axis], ends[crop_axis], crop_step))
    flow = list(cropped)
    if transpose:
        flow = [cropped[0], cropped[1], cropped[3], cropped[2]]

    np_type = _NP_DTYPE[elem_type]
    wt = rng.uniform(-0.5, 0.5, [8, c, 3, 3]).astype(np_type)
    b = rng.uniform(-0.5, 0.5, [8]).astype(np_type)
    nodes = [
        helper.make_node(
            "Resize",
            ["X", "", "scales"],
            ["U"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode=nearest_mode,
        ),
        helper.make_node("Slice", ["U", "starts", "ends", "axes", "steps"], ["S"]),
    ]
    conv_input = "S"
    if transpose:
        nodes.append(helper.make_node("Transpose", ["S"], ["T"], perm=[0, 1, 3, 2]))
        conv_input = "T"
    nodes.append(
        helper.make_node(
            "Conv",
            [conv_input, "W", "B"],
            ["Y"],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            strides=[1, 1],
        )
    )
    initializers = [
        helper.make_tensor(
            "scales",
            TensorProto.FLOAT,
            [4],
            [1.0, 1.0, float(spatial_scale), float(spatial_scale)],
        ),
        helper.make_tensor("starts", TensorProto.INT64, [4], starts),
        helper.make_tensor("ends", TensorProto.INT64, [4], ends),
        helper.make_tensor("axes", TensorProto.INT64, [4], [0, 1, 2, 3]),
        helper.make_tensor("steps", TensorProto.INT64, [4], steps),
        helper.make_tensor("W", elem_type, wt.shape, wt.ravel()),
        helper.make_tensor("B", elem_type, b.shape, b.ravel()),
    ]
    out_shape = [n, 8, flow[2], flow[3]]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("X", elem_type, in_shape)],
        [helper.make_tensor_value_info("Y", elem_type, out_shape)],
        initializers=initializers,
        opset=13,
    )


def _assert_resize_kept(dump_dir: Path) -> None:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
    ir = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in dumps)
    if "hip.rocmlir" not in ir and "wrap_rocmlir" not in ir:
        pytest.fail(
            "compiled IR never dispatched rocMLIR, so the negative check did not "
            "exercise the rocMLIR anchor pass"
        )
    if "hip.resize" not in ir and "wrap_resize" not in ir:
        pytest.fail(
            "the upsample was absorbed although its repeat view is not one the "
            "kernel can read; it must stay a resize"
        )


@pytest.mark.parametrize(
    "in_shape,spatial_scale,nearest_mode,crop_axis,transpose,elem_type",
    [
        # Odd-offset row crop, the case the first fold was written for.
        ([1, 8, 16, 16], 2, "floor", 2, False, TensorProto.FLOAT16),
        # Batch of 2, unequal height and width.
        ([2, 4, 8, 10], 2, "floor", 2, False, TensorProto.FLOAT16),
        # round_prefer_floor at scale 2 agrees with floor on every sample.
        ([1, 8, 16, 16], 2, "round_prefer_floor", 2, False, TensorProto.FLOAT16),
        # Column crop: the crop is on W, so the repeat must hold on that axis.
        ([1, 8, 16, 16], 2, "floor", 3, False, TensorProto.FLOAT16),
        # Scale 4 with floor.
        ([1, 4, 8, 8], 4, "floor", 2, False, TensorProto.FLOAT16),
        # f32 I/O.
        ([1, 8, 16, 16], 2, "floor", 2, False, TensorProto.FLOAT),
        # Crop then transpose: two absorbed input views in front of the conv.
        ([1, 8, 16, 16], 2, "floor", 2, True, TensorProto.FLOAT16),
    ],
    ids=[
        "rows_floor_x2",
        "rows_floor_x2_batch2",
        "rows_round_prefer_floor_x2",
        "cols_floor_x2",
        "rows_floor_x4",
        "rows_floor_x2_f32",
        "rows_transpose_floor_x2",
    ],
)
def test_nearest_upsample_crop_conv_rocmlir(
    model_runner,
    monkeypatch,
    request,
    in_shape,
    spatial_scale,
    nearest_mode,
    crop_axis,
    transpose,
    elem_type,
):
    """An odd-offset crop of a nearest upsample, behind any absorbed views, is
    read by the rocMLIR kernel together with the upsample."""
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="resize-crop-conv-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_resize_view_conv_model(
            in_shape,
            spatial_scale,
            nearest_mode,
            crop_axis,
            1,
            transpose,
            elem_type,
            seed=19,
        )
        x = (
            np.random.default_rng(7)
            .uniform(-1, 1, in_shape)
            .astype(_NP_DTYPE[elem_type])
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_resize_absorbed(Path(dump_dir))
    assert np.isfinite(actual[0]).all()
    tol = 2e-2 if elem_type == TensorProto.FLOAT16 else 1e-3
    compare_outputs(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "spatial_scale,nearest_mode,crop_step",
    [
        # A strided crop keeps every other row, so it is not an input view.
        (2, "floor", 2),
        # round_prefer_floor rounds some samples to the next pixel at scale 3.
        (3, "round_prefer_floor", 1),
    ],
    ids=["strided_crop_x2", "round_prefer_floor_x3"],
)
def test_nearest_upsample_behind_unabsorbed_view_stays_resize(
    model_runner, monkeypatch, request, spatial_scale, nearest_mode, crop_step
):
    """When the crop or the repeat view cannot be absorbed, the upsample stays a
    hip.resize and the kernel reads its output, with the same CPU parity."""
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    in_shape = [1, 8, 16, 16]
    with tempfile.TemporaryDirectory(prefix="resize-kept-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_resize_view_conv_model(
            in_shape,
            spatial_scale,
            nearest_mode,
            2,
            crop_step,
            False,
            TensorProto.FLOAT16,
            seed=23,
        )
        x = np.random.default_rng(9).uniform(-1, 1, in_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        _assert_resize_kept(Path(dump_dir))
    assert np.isfinite(actual[0]).all()
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)

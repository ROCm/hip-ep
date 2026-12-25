#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric tests for ONNX GridSample (4-D NCHW)."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_grid_sample_model(
    input_shape,
    grid_shape,
    dtype=np.float32,
    mode="bilinear",
    padding_mode="zeros",
    align_corners=0,
):
    tp = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}[dtype]
    n, c, _, _ = input_shape
    _, oh, ow, _ = grid_shape
    X = helper.make_tensor_value_info("X", tp, input_shape)
    Grid = helper.make_tensor_value_info("grid", tp, grid_shape)
    Y = helper.make_tensor_value_info("Y", tp, [n, c, oh, ow])
    node = helper.make_node(
        "GridSample",
        ["X", "grid"],
        ["Y"],
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    return make_model_from_nodes([node], [X, Grid], [Y], opset=17)


def _identity_grid(n, oh, ow, dtype):
    """Normalized grid covering the interior of [-1, 1]."""
    ys = np.linspace(-0.9, 0.9, oh, dtype=np.float32)
    xs = np.linspace(-0.9, 0.9, ow, dtype=np.float32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    grid = np.stack([grid_x, grid_y], axis=-1)
    return np.broadcast_to(grid, (n, oh, ow, 2)).astype(dtype, copy=True)


class TestGridSample:
    @pytest.mark.parametrize(
        "mode,padding_mode,align_corners",
        [
            ("bilinear", "zeros", 0),
            ("bilinear", "border", 0),
            ("nearest", "zeros", 0),
            ("bilinear", "zeros", 1),
        ],
    )
    def test_grid_sample_f32(self, model_runner, mode, padding_mode, align_corners):
        input_shape = [1, 3, 8, 8]
        grid_shape = [1, 4, 4, 2]
        model = _make_grid_sample_model(
            input_shape,
            grid_shape,
            np.float32,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        rng = np.random.default_rng(11)
        x = rng.uniform(-2, 2, input_shape).astype(np.float32)
        grid = _identity_grid(1, 4, 4, np.float32)
        actual, expected = model_runner.run_sample(model, [x, grid])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
    @pytest.mark.parametrize("align_corners", [0, 1])
    def test_grid_sample_out_of_range_grid(
        self, model_runner, mode, padding_mode, align_corners
    ):
        """Several batches and channels, with a grid that leaves [-1, 1]."""
        input_shape = [2, 5, 9, 11]
        grid_shape = [2, 6, 7, 2]
        model = _make_grid_sample_model(
            input_shape,
            grid_shape,
            np.float32,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        rng = np.random.default_rng(21)
        x = rng.uniform(-2, 2, input_shape).astype(np.float32)
        grid = rng.uniform(-1.3, 1.3, grid_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x, grid])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize(
        "input_shape,grid_shape",
        [
            ([1, 4096, 4, 4], [1, 1, 1, 2]),
            ([2, 601, 5, 6], [2, 7, 9, 2]),
        ],
    )
    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "reflection"])
    def test_grid_sample_few_pixels_many_channels(
        self, model_runner, input_shape, grid_shape, mode, padding_mode
    ):
        """A small output with many channels, so channels split across groups,
        the last of which is shorter than the rest."""
        model = _make_grid_sample_model(
            input_shape,
            grid_shape,
            np.float32,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=0,
        )
        rng = np.random.default_rng(23)
        x = rng.uniform(-2, 2, input_shape).astype(np.float32)
        grid = rng.uniform(-1.3, 1.3, grid_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x, grid])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    def test_grid_sample_f16_warp_border_align_corners(self, model_runner):
        """fp16 bilinear warp with border padding and align_corners=1."""
        input_shape = [1, 3, 24, 32]
        grid_shape = [1, 24, 32, 2]
        model = _make_grid_sample_model(
            input_shape,
            grid_shape,
            np.float16,
            mode="bilinear",
            padding_mode="border",
            align_corners=1,
        )
        rng = np.random.default_rng(22)
        x = rng.uniform(-2, 2, input_shape).astype(np.float16)
        ys, xs = np.meshgrid(
            np.linspace(-1, 1, 24), np.linspace(-1, 1, 32), indexing="ij"
        )
        grid = np.stack([xs + 0.05 * np.sin(3 * ys), ys - 0.05], axis=-1)
        grid = grid[None].astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x, grid])
        compare_outputs(actual, expected, atol=2e-3, rtol=1e-3)

    def test_grid_sample_f16(self, model_runner):
        input_shape = [1, 2, 8, 8]
        grid_shape = [1, 3, 3, 2]
        model = _make_grid_sample_model(
            input_shape, grid_shape, np.float16, mode="bilinear"
        )
        rng = np.random.default_rng(12)
        x = rng.uniform(-2, 2, input_shape).astype(np.float16)
        grid = _identity_grid(1, 3, 3, np.float16)
        actual, expected = model_runner.run_sample(model, [x, grid])
        compare_outputs(actual, expected, atol=2e-3, rtol=1e-3)

    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    def test_grid_sample_huge_grid(self, model_runner, mode):
        """Grid points so far outside [-1, 1] that the source coordinate
        exceeds the int range must still sample the zero padding, not memory
        far past the input. Zero padding only: the ORT CPU reference returns 0
        rather than the edge pixel for border padding at such coordinates."""
        input_shape = [2, 4, 15, 25]
        grid_shape = [2, 9, 8, 2]
        model = _make_grid_sample_model(input_shape, grid_shape, np.float32, mode=mode)
        rng = np.random.default_rng(31)
        x = rng.uniform(-2, 2, input_shape).astype(np.float32)
        grid = rng.uniform(-1.3, 1.3, grid_shape).astype(np.float32)
        big = rng.random(grid_shape) < 0.3
        grid[big] = np.where(rng.random(int(big.sum())) < 0.5, 1e12, -1e12)
        actual, expected = model_runner.run_sample(model, [x, grid])
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
    def test_grid_sample_nonfinite_grid(self, model_runner, dtype, mode, padding_mode):
        """Infinite and NaN grid points (an fp16 grid overflowing upstream)
        must not fault and must leave every other output pixel exact. ONNX
        leaves the value sampled at a non-finite point unspecified, so only
        the finite points are compared; the kernel returns padding there."""
        input_shape = [2, 32, 15, 25]
        grid_shape = [2, 500, 8, 2]
        model = _make_grid_sample_model(
            input_shape, grid_shape, dtype, mode=mode, padding_mode=padding_mode
        )
        rng = np.random.default_rng(32)
        x = rng.uniform(-2, 2, input_shape).astype(dtype)
        grid = rng.uniform(-1.3, 1.3, grid_shape).astype(dtype)
        special = rng.random(grid_shape) < 0.2
        grid[special] = rng.choice([np.inf, -np.inf, np.nan], int(special.sum()))
        actual, expected = model_runner.run_sample(model, [x, grid])
        assert np.isfinite(actual[0]).all()
        finite = np.isfinite(grid).all(axis=-1)[:, None]
        tol = 2e-3 if dtype == np.float16 else 1e-5
        compare_outputs(
            [np.where(finite, actual[0], 0)],
            [np.where(finite, expected[0], 0)],
            atol=tol,
            rtol=tol,
        )

    @pytest.mark.parametrize("mode", ["bilinear", "nearest"])
    @pytest.mark.parametrize("padding_mode", ["border", "reflection"])
    def test_grid_sample_scaling_overflow(self, model_runner, mode, padding_mode):
        """Finite f32 grid values that overflow pixel scaling (e.g. +-FLT_MAX
        with width 4, align_corners=1) must pick the right/left border by sign
        in border mode and reduce modulo 4 before scaling in reflection mode."""
        input_shape = [1, 1, 4, 4]
        grid_shape = [1, 1, 4, 2]
        model = _make_grid_sample_model(
            input_shape,
            grid_shape,
            np.float32,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=1,
        )
        x = np.arange(16, dtype=np.float32).reshape(input_shape)
        fmax = np.finfo(np.float32).max
        overflow_grid = np.array(
            [[[[fmax, 0.0], [-fmax, 0.0], [0.0, fmax], [0.0, -fmax]]]],
            dtype=np.float32,
        )
        if padding_mode == "border":
            vals = (
                [9.0, 6.0, 13.5, 1.5] if mode == "bilinear" else [11.0, 8.0, 14.0, 2.0]
            )
        else:
            # +-FLT_MAX is an exact multiple of 4 in IEEE 754 binary32, so all
            # four grid points reflect to (0.0, 0.0) -> pixel (1.5, 1.5).
            vals = (
                [7.5, 7.5, 7.5, 7.5] if mode == "bilinear" else [10.0, 10.0, 10.0, 10.0]
            )
        expected = np.array(vals, dtype=np.float32).reshape(1, 1, 1, 4)

        actual, _ = model_runner.run_sample(model, [x, overflow_grid])
        compare_outputs(actual, [expected], atol=1e-5, rtol=1e-5)

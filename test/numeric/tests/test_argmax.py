#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric coverage for ONNX ArgMax against the ORT CPU reference.

Indices are bit-exact (atol=0). Ties and NaNs are included so
select_last_index is checked, not only the unique-maximum case. ui32 and
ui64 are intentionally absent: the kernel has no unsigned 32/64 compare.
bfloat16 uses ml_dtypes, the same representation ORT accepts.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
from onnx import helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _out_shape(shape: list[int], axis: int, keepdims: int) -> list[int]:
    axis = axis if axis >= 0 else axis + len(shape)
    out = list(shape)
    if keepdims:
        out[axis] = 1
    else:
        del out[axis]
    return out


def _make_argmax_model(
    shape: list[int],
    axis: int,
    keepdims: int,
    select_last_index: int,
    dtype: np.dtype,
):
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("x", tp, list(shape))
    y = helper.make_tensor_value_info(
        "y", np_to_onnx_type(np.int64), _out_shape(shape, axis, keepdims)
    )
    node = helper.make_node(
        "ArgMax",
        ["x"],
        ["y"],
        axis=axis,
        keepdims=keepdims,
        select_last_index=select_last_index,
    )
    return make_model_from_nodes([node], [x], [y])


class TestArgMax:
    @pytest.mark.parametrize(
        "dtype",
        [
            np.float16,
            np.float32,
            np.float64,
            ml_dtypes.bfloat16,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
        ],
    )
    @pytest.mark.parametrize("keepdims", [0, 1])
    @pytest.mark.parametrize("axis", [0, -1])
    def test_unique_max(self, model_runner, dtype, keepdims, axis):
        shape = [2, 5]
        model = _make_argmax_model(shape, axis, keepdims, 0, dtype)
        rng = np.random.default_rng(7)
        # Distinct values along each reduced slice.
        cols = np.stack([rng.permutation(shape[1]) for _ in range(shape[0])])
        x = cols.astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("select_last_index", [0, 1])
    def test_ties(self, model_runner, select_last_index):
        # Row 0: max 3 at indices 1 and 2. First -> 1, last -> 2.
        # Row 1: max 4 only at index 0.
        x = np.array([[1, 3, 3, 2], [4, 0, 1, 2]], dtype=np.int32)
        model = _make_argmax_model(
            list(x.shape),
            axis=1,
            keepdims=0,
            select_last_index=select_last_index,
            dtype=np.int32,
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    @pytest.mark.parametrize("select_last_index", [0, 1])
    def test_nan(self, model_runner, dtype, select_last_index):
        # Row 0: NaN at indices 1 and 3. First -> 1, last -> 3.
        # Row 1: NaN only at index 0, so both attributes select 0.
        x = np.array(
            [[1.0, np.nan, 0.0, np.nan], [np.nan, 4.0, 2.0, 3.0]],
            dtype=dtype,
        )
        model = _make_argmax_model(
            list(x.shape),
            axis=1,
            keepdims=0,
            select_last_index=select_last_index,
            dtype=dtype,
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_negative_axis_keepdims(self, model_runner):
        x = np.array([[0, 2, 1], [5, 5, 1]], dtype=np.float32)
        model = _make_argmax_model(
            list(x.shape), axis=-1, keepdims=1, select_last_index=1, dtype=np.float32
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_empty_reduction_axis_fails(self, model_runner):
        # Dynamic extent so the zero length is a runtime shape, not a
        # compile-time reject. A nonempty run proves the graph compiles;
        # the empty axis must then fail instead of returning unwritten indices.
        import onnxruntime as ort

        x_info = helper.make_tensor_value_info(
            "x", np_to_onnx_type(np.float32), ["N", "M"]
        )
        y_info = helper.make_tensor_value_info("y", np_to_onnx_type(np.int64), ["N"])
        node = helper.make_node(
            "ArgMax",
            ["x"],
            ["y"],
            axis=1,
            keepdims=0,
            select_last_index=0,
        )
        model = make_model_from_nodes([node], [x_info], [y_info])
        nonempty = np.array([[1.0, 3.0, 2.0], [0.0, 4.0, 1.0]], dtype=np.float32)
        actual, expected = model_runner.run_sample(
            model, [nonempty], name="argmax_dynamic_nonempty"
        )
        compare_outputs(actual, expected, atol=0)

        empty = np.zeros((2, 0), dtype=np.float32)
        with pytest.raises(ort.OrtException):
            model_runner.run_sample(model, [empty], name="argmax_empty_axis")


# The kernel takes a block-per-row path for reduction axes of at least 64
# elements (see arg_max_kernel.hip). These layouts cover contiguous and strided
# reads, plus the thread-per-row path for many short rows, so each dispatch
# branch is exercised.
_BLOCK_LAYOUTS = {
    # (rows, axis_size, axis): contiguous reads, few rows.
    "last": (8, 100, -1),
    # Strided reads (axis 0), rows under the strided row cutoff.
    "strided": (102, 100, 0),
    # Contiguous, wide axis: block path even with many rows (> 1024).
    "wide_last": (1056, 512, -1),
    # Contiguous, many rows, short axis: thread-per-row path.
    "thread_last": (2048, 64, -1),
}


def _layout_array(layout: str, dtype, base2d: np.ndarray) -> tuple[np.ndarray, int]:
    _, _, axis = _BLOCK_LAYOUTS[layout]
    x = base2d if axis == -1 else base2d.T
    return np.ascontiguousarray(x).astype(dtype), axis


def _numpy_argmax(x: np.ndarray, axis: int, select_last: int) -> np.ndarray:
    """Expected indices under the kernel's documented NaN rule.

    The kernel follows numpy.argmax: NaN outranks every finite value, the
    first NaN wins, and the last NaN wins when select_last is set. The
    harness's ORT CPU reference does not follow this rule for NaNs after the
    first element, so NaN cases compare against this instead. Inputs contain no
    infinities, so mapping NaN to +inf preserves the ordering.
    """
    v = x.astype(np.float64)
    v = np.where(np.isnan(v), np.inf, v)
    if not select_last:
        return np.argmax(v, axis=axis).astype(np.int64)
    n = v.shape[axis]
    return (n - 1 - np.argmax(np.flip(v, axis=axis), axis=axis)).astype(np.int64)


class TestArgMaxBlockPath:
    # bfloat16, int16 and uint16 are left out: the harness cannot map bfloat16
    # to an ONNX type, and ORT's CPU reference has no int16/uint16 ArgMax.
    @pytest.mark.parametrize(
        "dtype",
        [
            np.float16,
            np.float32,
            np.float64,
            np.int8,
            np.int32,
            np.int64,
            np.uint8,
        ],
    )
    @pytest.mark.parametrize("layout", list(_BLOCK_LAYOUTS))
    def test_unique_max(self, model_runner, dtype, layout):
        rows, n, _ = _BLOCK_LAYOUTS[layout]
        rng = np.random.default_rng(11)
        # Distinct values along each reduced slice; n stays within int8 range.
        base = np.stack([rng.permutation(n) for _ in range(rows)])
        x, axis = _layout_array(layout, dtype, base)
        model = _make_argmax_model(list(x.shape), axis, 0, 0, dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
    @pytest.mark.parametrize("layout", list(_BLOCK_LAYOUTS))
    @pytest.mark.parametrize("select_last_index", [0, 1])
    def test_ties(self, model_runner, dtype, layout, select_last_index):
        rows, n, _ = _BLOCK_LAYOUTS[layout]
        rng = np.random.default_rng(13)
        base = rng.integers(-5, 5, size=(rows, n)).astype(np.float64)
        # Two maxima per slice, placed at random positions so they can fall in
        # different thread lanes of the block reduction.
        for r in range(rows):
            a, b = sorted(rng.choice(n, 2, replace=False))
            base[r, a] = 5
            base[r, b] = 5
        x, axis = _layout_array(layout, dtype, base)
        model = _make_argmax_model(list(x.shape), axis, 0, select_last_index, dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    @pytest.mark.parametrize("layout", list(_BLOCK_LAYOUTS))
    @pytest.mark.parametrize("select_last_index", [0, 1])
    def test_nan(self, model_runner, dtype, layout, select_last_index):
        rows, n, _ = _BLOCK_LAYOUTS[layout]
        rng = np.random.default_rng(17)
        base = rng.uniform(-4, 4, size=(rows, n))
        # Every other slice holds two NaNs, which outrank the finite maximum.
        for r in range(0, rows, 2):
            a, b = sorted(rng.choice(n, 2, replace=False))
            base[r, a] = np.nan
            base[r, b] = np.nan
        x, axis = _layout_array(layout, dtype, base)
        model = _make_argmax_model(list(x.shape), axis, 0, select_last_index, dtype)
        actual, _ = model_runner.run_sample(model, [x])
        expected = _numpy_argmax(x, axis, select_last_index)
        compare_outputs(actual, [expected], atol=0)

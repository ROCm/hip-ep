#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Execute ranked and unranked onnx.Slice cases with dynamic extents.

The lit tests check the lowered IR. These runs check that consumers observe the
logical Slice extent, not the backing capacity, for both runtime bounds and a
ranked result that is empty at runtime.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_F32 = TensorProto.FLOAT
_I32 = TensorProto.INT32
_I64 = TensorProto.INT64
_BOOL = TensorProto.BOOL


def _loop_model(body_nodes, body_initializers, row_shape, trip=3):
    """Loop over ``x[8,4]`` that scans the body's ``row`` output.

    ``x_in`` is loop-carried without a declared shape, as in a TF export, so
    ORT cannot type a Slice of it and the importer leaves the result unranked.
    """
    x = helper.make_tensor_value_info("x", _F32, [8, 4])
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["cond_in"], ["cond_out"]),
            helper.make_node("Identity", ["x_in"], ["x_out"]),
            *body_nodes,
        ],
        "body",
        [
            helper.make_tensor_value_info("iter", _I64, []),
            helper.make_tensor_value_info("cond_in", _BOOL, []),
            helper.make_tensor_value_info("x_in", _F32, None),
        ],
        [
            helper.make_tensor_value_info("cond_out", _BOOL, []),
            helper.make_tensor_value_info("x_out", _F32, None),
            helper.make_tensor_value_info("row", _F32, None),
        ],
        initializer=body_initializers,
    )
    trip_init = numpy_helper.from_array(np.array(trip, dtype=np.int64), "trip")
    cond_init = numpy_helper.from_array(np.array(True), "cond")
    node = helper.make_node(
        "Loop", ["trip", "cond", "x"], ["x_final", "scan"], body=body
    )
    return make_model_from_nodes(
        [node],
        [x],
        [
            helper.make_tensor_value_info("x_final", _F32, [8, 4]),
            helper.make_tensor_value_info("scan", _F32, [None, *row_shape]),
        ],
        initializers=[trip_init, cond_init],
    )


def _loop_same_bounds_model():
    """``Slice(x_in, b, b, axes=[0])``: one runtime value for both bounds.

    The slice is empty at compile time, so it lowers to a bare tensor.empty
    with no hip.slice. A mean over the empty axis is undefined in ONNX, so
    the row reduces axis 1 instead: one mean per kept row, which is none.
    """
    initializers = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), "vec1"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axis0"),
    ]
    nodes = [
        helper.make_node("Reshape", ["iter", "vec1"], ["bound"]),
        helper.make_node("Slice", ["x_in", "bound", "bound", "axis0"], ["empty"]),
        helper.make_node("ReduceMean", ["empty"], ["row"], axes=[1], keepdims=0),
    ]
    return _loop_model(nodes, initializers, [None])


def _loop_strided_tail_model():
    """Every second column from ``-3`` to a clamped runtime end, i32 bounds.

    Axis 1 is sliced, not the leading one. The start is negative, the end
    ``iter + 10`` is past the 4 columns and clamps, and the step is 2, so each
    iteration keeps columns 1 and 3. The scan row is the mean of those two
    columns for each of the 8 rows.
    """
    initializers = [
        numpy_helper.from_array(np.array(10, dtype=np.int64), "ten"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "vec1"),
        numpy_helper.from_array(np.array([-3], dtype=np.int32), "start"),
        numpy_helper.from_array(np.array([1], dtype=np.int32), "axis1"),
        numpy_helper.from_array(np.array([2], dtype=np.int32), "step2"),
    ]
    nodes = [
        helper.make_node("Add", ["iter", "ten"], ["end_scalar"]),
        helper.make_node("Reshape", ["end_scalar", "vec1"], ["end_i64"]),
        helper.make_node("Cast", ["end_i64"], ["end"], to=_I32),
        helper.make_node("Slice", ["x_in", "start", "end", "axis1", "step2"], ["cols"]),
        helper.make_node("ReduceMean", ["cols"], ["row"], axes=[1], keepdims=0),
    ]
    return _loop_model(nodes, initializers, [8])


def _loop_prefix_model(trip: int, *, offset: int = 1):
    """Scan row i is the mean of the first i+offset rows of ``x[8,4]``.

    With ``offset=0`` the first iteration's slice is empty, and ORT gives 0
    for its mean.
    """
    initializers = [
        numpy_helper.from_array(np.array(offset, dtype=np.int64), "one"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "vec1"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_vec"),
    ]
    nodes = [
        helper.make_node("Add", ["iter", "one"], ["end_scalar"]),
        helper.make_node("Reshape", ["end_scalar", "vec1"], ["end_vec"]),
        helper.make_node(
            "Slice", ["x_in", "zero_vec", "end_vec", "zero_vec"], ["prefix"]
        ),
        helper.make_node("ReduceMean", ["prefix"], ["row"], axes=[0], keepdims=0),
    ]
    return _loop_model(nodes, initializers, [4], trip=trip)


def _ranked_dynamic_empty_slice_shape_model():
    """Shape of a ranked Slice whose dynamic input extent makes it empty."""
    initializers = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), "starts"),
        numpy_helper.from_array(
            np.array([np.iinfo(np.int64).max], dtype=np.int64), "ends"
        ),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "axes"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "steps"),
    ]
    nodes = [
        helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["sliced"]),
        helper.make_node("Shape", ["sliced"], ["sliced_shape"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _F32, [1, 1, None, 512])],
        [helper.make_tensor_value_info("sliced_shape", _I64, [4])],
        initializers=initializers,
    )


_GRID = 6
_CHANNELS = 3


def _crop_after_computed_reshape_model(dtype):
    """``x[batch, rows * 6, 3]`` cropped to the height and width of ``ref``.

    A Reshape splits the token dim into rows of 6. Two entries of its target
    are quotients of ``Shape`` entries, so the target is not a constant and
    ORT cannot type anything after the Reshape. Two Slices then crop one axis
    each. Their ends are the height and the width of ``ref``, which are known
    only at run time, and the Add needs the cropped extents.
    """
    tp = np_to_onnx_type(dtype)
    initializers = [
        numpy_helper.from_array(np.array(1, dtype=np.int64), "i1"),
        numpy_helper.from_array(np.array(2, dtype=np.int64), "i2"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_vec"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "one_vec"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "two_vec"),
        numpy_helper.from_array(np.array([_GRID], dtype=np.int64), "grid_vec"),
        numpy_helper.from_array(np.array([_GRID, _CHANNELS], dtype=np.int64), "tail"),
    ]
    nodes = [
        helper.make_node("Shape", ["x"], ["x_shape"]),
        helper.make_node("Gather", ["x_shape", "zero_vec"], ["batch_dim"], axis=0),
        helper.make_node("Gather", ["x_shape", "one_vec"], ["tokens"], axis=0),
        helper.make_node("Mul", ["batch_dim", "tokens"], ["batch_tokens"]),
        helper.make_node("Div", ["batch_tokens", "tokens"], ["batch_vec"]),
        helper.make_node("Div", ["tokens", "grid_vec"], ["rows_vec"]),
        helper.make_node(
            "Concat", ["batch_vec", "rows_vec", "tail"], ["target"], axis=0
        ),
        helper.make_node("Reshape", ["x", "target"], ["grid"]),
        helper.make_node("Shape", ["ref"], ["ref_shape"]),
        helper.make_node("Gather", ["ref_shape", "i1"], ["height"], axis=0),
        helper.make_node("Unsqueeze", ["height", "zero_vec"], ["height_vec"]),
        helper.make_node("Gather", ["ref_shape", "i2"], ["width"], axis=0),
        helper.make_node("Unsqueeze", ["width", "zero_vec"], ["width_vec"]),
        helper.make_node(
            "Slice", ["grid", "zero_vec", "height_vec", "one_vec", "one_vec"], ["rows"]
        ),
        helper.make_node(
            "Slice", ["rows", "zero_vec", "width_vec", "two_vec", "one_vec"], ["crop"]
        ),
        helper.make_node("Add", ["crop", "ref"], ["sum"]),
        # Keeps the Add result interior: a graph output has a declared shape.
        helper.make_node("Sigmoid", ["sum"], ["y"]),
    ]
    x = helper.make_tensor_value_info("x", tp, ["batch", "tokens", _CHANNELS])
    ref = helper.make_tensor_value_info("ref", tp, ["batch", "h", "w", _CHANNELS])
    y = helper.make_tensor_value_info("y", tp, [None, None, None, _CHANNELS])
    # Opset 13: from opset 14 a Reshape with a computed target still gets its
    # rank from the length of the target, and nothing arrives unranked.
    return make_model_from_nodes(
        nodes, [x, ref], [y], initializers=initializers, opset=13
    )


def _dynamic_k1_slice_model(shape, dtype, index_dtype):
    x = helper.make_tensor_value_info("x", dtype, shape)
    starts = helper.make_tensor_value_info("starts", index_dtype, [1])
    ends = helper.make_tensor_value_info("ends", index_dtype, [1])
    axes = helper.make_tensor_value_info("axes", index_dtype, [1])
    steps = helper.make_tensor_value_info("steps", index_dtype, [1])
    output = helper.make_tensor_value_info("y", dtype, [None] * len(shape))
    node = helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["y"])
    return make_model_from_nodes([node], [x, starts, ends, axes, steps], [output])


class TestSliceRuntimeBounds:
    def test_rank3_fp16_dynamic_single_index(self, model_runner):
        model = _dynamic_k1_slice_model([2, 3, 4], TensorProto.FLOAT16, _I32)
        x = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
        starts = np.array([-3], dtype=np.int32)
        ends = np.array([5], dtype=np.int32)
        axes = np.array([1], dtype=np.int32)
        steps = np.array([2], dtype=np.int32)
        actual, expected = model_runner.run_sample(
            model, [x, starts, ends, axes, steps]
        )
        compare_outputs(actual, expected, atol=0)

    def test_rank2_int64_dynamic_single_index(self, model_runner):
        model = _dynamic_k1_slice_model([3, 4], TensorProto.INT64, _I64)
        x = np.arange(12, dtype=np.int64).reshape(3, 4)
        starts = np.array([-2], dtype=np.int64)
        ends = np.array([np.iinfo(np.int64).max], dtype=np.int64)
        axes = np.array([-1], dtype=np.int64)
        steps = np.array([2], dtype=np.int64)
        actual, expected = model_runner.run_sample(
            model, [x, starts, ends, axes, steps]
        )
        compare_outputs(actual, expected, atol=0)

    def test_ranked_dynamic_empty_slice_shape(self, model_runner):
        model = _ranked_dynamic_empty_slice_shape_model()
        x = np.ones((1, 1, 1, 512), dtype=np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        expected_shape = np.array([1, 1, 0, 512], dtype=np.int64)
        np.testing.assert_array_equal(expected[0], expected_shape)
        np.testing.assert_array_equal(actual[0], expected_shape)

    def test_loop_body_prefix(self, model_runner):
        model = _loop_prefix_model(3)
        x = np.arange(1, 33, dtype=np.float32).reshape(8, 4)
        actual, expected = model_runner.run_sample(model, [x])
        assert actual[1].shape == (3, 4)
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    def test_loop_body_empty_prefix(self, model_runner):
        model = _loop_prefix_model(3, offset=0)
        x = np.arange(1, 33, dtype=np.float32).reshape(8, 4)
        actual, expected = model_runner.run_sample(model, [x])
        assert actual[1].shape == (3, 4)
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    def test_loop_body_same_bounds(self, model_runner):
        model = _loop_same_bounds_model()
        x = np.arange(1, 33, dtype=np.float32).reshape(8, 4)
        actual, expected = model_runner.run_sample(model, [x])
        # The scan holds no elements, which compare_outputs cannot reduce.
        assert actual[1].shape == expected[1].shape == (3, 0)
        compare_outputs(actual[:1], expected[:1], atol=1e-5, rtol=1e-5)

    def test_loop_body_strided_tail(self, model_runner):
        model = _loop_strided_tail_model()
        x = np.arange(1, 33, dtype=np.float32).reshape(8, 4)
        actual, expected = model_runner.run_sample(model, [x])
        assert actual[1].shape == (3, 8)
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)


class TestSliceUnrankedRuntimeEnds:
    """Slices outside a loop whose results have no rank at import.

    The compiler has to give each Slice its rank before lowering it, with the
    cropped axis left to run time, so that the ops after it can be lowered
    and see the cropped extent.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "batch,height,width",
        [(1, 4, 5), (3, 6, 2), (2, 1, 6)],
        ids=["crop_both", "full_height", "full_width"],
    )
    def test_crop_after_computed_reshape(
        self, model_runner, dtype, batch, height, width
    ):
        model = _crop_after_computed_reshape_model(dtype)
        rng = np.random.default_rng(batch * 100 + height * 10 + width)
        x = rng.uniform(-1, 1, [batch, _GRID * _GRID, _CHANNELS]).astype(dtype)
        ref = rng.uniform(-1, 1, [batch, height, width, _CHANNELS]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x, ref])
        assert actual[0].shape == (batch, height, width, _CHANNELS)
        tol = 1e-5 if dtype == np.float32 else 1e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize("start,end", [(1, 5), (2, 6)], ids=["mid", "tail"])
    def test_crop_after_computed_reshape_int32_runtime_starts(
        self, model_runner, start, end
    ):
        """Unranked Slice with int32 runtime starts and ends."""
        initializers = [
            numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_vec"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "one_vec"),
            numpy_helper.from_array(np.array([1], dtype=np.int32), "axis_i32"),
            numpy_helper.from_array(np.array([1], dtype=np.int32), "step_i32"),
            numpy_helper.from_array(np.array([_GRID], dtype=np.int64), "grid_vec"),
            numpy_helper.from_array(
                np.array([_GRID, _CHANNELS], dtype=np.int64), "tail"
            ),
        ]
        nodes = [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "zero_vec"], ["batch_dim"], axis=0),
            helper.make_node("Gather", ["x_shape", "one_vec"], ["tokens"], axis=0),
            helper.make_node("Mul", ["batch_dim", "tokens"], ["batch_tokens"]),
            helper.make_node("Div", ["batch_tokens", "tokens"], ["batch_vec"]),
            helper.make_node("Div", ["tokens", "grid_vec"], ["rows_vec"]),
            helper.make_node(
                "Concat", ["batch_vec", "rows_vec", "tail"], ["target"], axis=0
            ),
            helper.make_node("Reshape", ["x", "target"], ["grid"]),
            helper.make_node(
                "Slice",
                ["grid", "starts", "ends", "axis_i32", "step_i32"],
                ["cropped"],
            ),
            helper.make_node("Sigmoid", ["cropped"], ["y"]),
        ]
        inputs = [
            helper.make_tensor_value_info("x", _F32, ["batch", "tokens", _CHANNELS]),
            helper.make_tensor_value_info("starts", _I32, [1]),
            helper.make_tensor_value_info("ends", _I32, [1]),
        ]
        outputs = [
            helper.make_tensor_value_info("y", _F32, [None, None, _GRID, _CHANNELS])
        ]
        model = make_model_from_nodes(
            nodes, inputs, outputs, initializers=initializers, opset=13
        )
        rng = np.random.default_rng(700 + start * 10 + end)
        x = rng.uniform(-1, 1, [2, _GRID * _GRID, _CHANNELS]).astype(np.float32)
        starts_a = np.array([start], dtype=np.int32)
        ends_a = np.array([end], dtype=np.int32)
        actual, expected = model_runner.run_sample(model, [x, starts_a, ends_a])
        assert actual[0].shape == (2, end - start, _GRID, _CHANNELS)
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

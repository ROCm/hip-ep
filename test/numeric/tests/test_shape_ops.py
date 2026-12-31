#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for data-rearrangement / shape ops: Tile, Expand, Pad, GatherND,
Slice, ScatterND, DepthToSpace, and SpaceToDepth.

Tile, Expand, Pad, GatherND, Slice, and ScatterND are added by the
qwen-vision-kernels PR. They share a common
property: the **shape** of an output depends on a graph-time tensor (repeats
for Tile, shape for Expand, pads for Pad, indices for GatherND, starts/ends
for Slice, indices for ScatterND). The runtime D2H-reads these small tensors
once per call and dispatches a host-built launch -- so the test must pin
both the value tensors and the data tensor in the same model.

Per the runtime dtype tables in lib/Runtime/real/<op>.cpp the supported
data dtype set is:

    Tile      : f16, f32, i32, i64
    Expand    : f16, f32, i32, i64
    Pad       : f16, f32, i32, i64       (modes: constant, reflect, edge, wrap)
    GatherND  : f16, f32, i32, i64, i8, u8 (indices: int64 only)
    Slice     : every 1, 2, 4 and 8 byte dtype, bool included
                                         (starts/ends/axes/steps: int32 or int64)
    ScatterND : f16, f32, i32, i64       (indices: int64 only;
                                          reductions: none, add, mul, min, max)
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import bitwise_equal, compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


# ---------------------------------------------------------------------------
# Concat
# ---------------------------------------------------------------------------
#
# Concat doesn't have a runtime kernel of its own -- ConcatConversion.cpp
# decomposes it into `tensor.empty + tensor.insert_slice`, which bufferize to
# `memref.subview + memref.copy`. For non-leading axes the destination
# `memref.subview` is STRIDED relative to the contiguous source, and the
# runtime `memrefCopy` helper in lib/Runtime/real/hip.cpp must honour those
# strides. A previous flat-memcpy implementation silently corrupted the
# output whenever axis != 0 (the second insert_slice's contiguous source
# overran the first one's slot, producing values that look like a
# stride-shifted version of the last input). Symptom on Qwen 3.5 vision:
# a `Reshape -> Unsqueeze -> Concat(axis=-1) -> Expand -> Tile` chain
# returning only the second input's data shifted by one element.
def _make_concat_model(dtype, input_shapes: list[list[int]], axis: int):
    """Build a model with a single onnx.Concat across N graph inputs."""
    tp = np_to_onnx_type(dtype)
    inputs = [
        helper.make_tensor_value_info(f"X{i}", tp, list(s))
        for i, s in enumerate(input_shapes)
    ]
    rank = len(input_shapes[0])
    norm_axis = axis if axis >= 0 else axis + rank
    out_shape = list(input_shapes[0])
    out_shape[norm_axis] = sum(s[norm_axis] for s in input_shapes)
    Y = helper.make_tensor_value_info("Y", tp, out_shape)
    node = helper.make_node(
        "Concat", [f"X{i}" for i in range(len(input_shapes))], ["Y"], axis=axis
    )
    return make_model_from_nodes([node], inputs, [Y])


class TestConcat:
    @pytest.mark.parametrize(
        "dtype,shapes,axis",
        [
            # Leading-axis concat -- destination subview is contiguous,
            # exercises the flat memcpy fast path.
            (np.float16, [[2, 4], [3, 4]], 0),
            (np.float32, [[1, 8], [2, 8], [3, 8]], 0),
            # Non-leading axes -- destination subview is STRIDED, exercises
            # the hipMemcpy2DAsync tier (rowStart == 1 in memrefCopy).
            (np.float32, [[2, 3], [2, 4], [2, 5]], 1),
            (np.float16, [[2, 3], [2, 4], [2, 5]], -1),
            # The Qwen 3.5 vision reproducer: int64 indices, two rank-2
            # singleton-trailing-dim inputs concatenated along the last
            # axis. Before the strided-memrefCopy fix this returned the
            # second input's values shifted by one element.
            (np.int64, [[1024, 1], [1024, 1]], -1),
            # Higher rank: rank-3 concat on the middle axis. After the
            # contiguous-suffix detection this is also rowStart == 1
            # (the entire last dim plus the per-input middle dim form one
            # contiguous "row" against the outer dim 0).
            (np.float32, [[2, 3, 5], [2, 4, 5]], 1),
            # Higher rank, last-axis concat -- rowStart == 2 in
            # memrefCopy, exercises the generic per-row tier.
            (np.float16, [[2, 3, 4], [2, 3, 5]], -1),
        ],
    )
    def test_concat(self, model_runner, dtype, shapes, axis):
        model = _make_concat_model(dtype, shapes, axis)
        rng = np.random.default_rng(700 + len(shapes))
        feeds = []
        for i, s in enumerate(shapes):
            if np.issubdtype(dtype, np.integer):
                feeds.append(rng.integers(-100, 100, s, dtype=dtype))
            else:
                feeds.append(rng.uniform(-2.0, 2.0, s).astype(dtype))
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0)

    # Static concats with more than one row before the axis and >= 4096
    # output elements lower to hip.concat: one launch reads every input.
    @pytest.mark.parametrize(
        "dtype,shapes,axis",
        [
            # Interleave: every input one element wide.
            (np.float32, [[64, 64, 1], [64, 64, 1]], -1),
            (np.int64, [[128, 40, 1], [128, 40, 1], [128, 40, 1]], 2),
            # Uneven last-axis widths, 2-byte elements.
            (np.float16, [[64, 8, 3], [64, 8, 5], [64, 8, 7]], -1),
            # Rows of 16-byte multiples take the vector path.
            (np.float32, [[16, 3, 64], [16, 5, 64]], 1),
            (np.float32, [[64, 64, 4], [64, 64, 4]], -1),
            # More inputs than one launch takes (16): later inputs go in a
            # second launch writing its own column window.
            (np.float32, [[256, 1]] * 20, 1),
            # Concat along an interior axis of a rank-4 tensor.
            (np.float32, [[8, 1, 192, 51], [8, 1, 192, 49]], 3),
            # Bool: one byte per element.
            (np.bool_, [[64, 64, 1], [64, 64, 3]], -1),
        ],
    )
    def test_concat_single_launch(self, model_runner, dtype, shapes, axis):
        model = _make_concat_model(dtype, shapes, axis)
        rng = np.random.default_rng(750 + len(shapes))
        feeds = []
        for i, s in enumerate(shapes):
            if dtype == np.bool_:
                feeds.append(rng.integers(0, 2, s).astype(np.bool_))
            elif np.issubdtype(dtype, np.integer):
                feeds.append(rng.integers(-100, 100, s, dtype=dtype))
            else:
                feeds.append(rng.uniform(-2.0, 2.0, s).astype(dtype))
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# Tier-3 strided memref.copy kernel (hip_strided_copy)
# ---------------------------------------------------------------------------
#
# A last-axis Concat on rank >= 3 produces a destination `memref.subview`
# whose contiguous suffix is only the innermost dim, so two or more outer
# dims remain strided (rowStart >= 2 in memrefCopy). That is the generic
# "Tier 3" regime, which the parallel `hip_strided_copy` kernel now handles
# in a single launch instead of one hipMemcpyAsync per row. These cases pin
# that path numerically against the ORT CPU reference, across the element
# widths the kernel templates on (2/4/8 bytes) and with outer extents large
# enough to span multiple thread blocks plus the grid-stride remainder.
class TestStridedCopyTier3:
    @pytest.mark.parametrize(
        "dtype,shapes,axis",
        [
            # rank-3, last axis -> rowStart == 2 (outerRank == 2).
            (np.float16, [[8, 16, 4], [8, 16, 4]], -1),  # 2-byte elems
            (np.float32, [[8, 16, 5], [8, 16, 3]], -1),  # 4-byte elems
            (np.int32, [[6, 9, 4], [6, 9, 7]], -1),  # 4-byte elems
            (np.int64, [[5, 7, 3], [5, 7, 6]], -1),  # 8-byte elems
            # Large outer extent: 4096 rows forces grid clamp + grid-stride loop.
            (np.float16, [[64, 64, 2], [64, 64, 2]], -1),
            # rank-4, last axis -> rowStart == 3 (outerRank == 3).
            (np.float32, [[2, 3, 4, 5], [2, 3, 4, 6]], -1),
            (np.int64, [[2, 2, 3, 4], [2, 2, 3, 4]], -1),
        ],
    )
    def test_concat_last_axis_strided(self, model_runner, dtype, shapes, axis):
        model = _make_concat_model(dtype, shapes, axis)
        rng = np.random.default_rng(800 + sum(shapes[0]))
        feeds = []
        for s in shapes:
            if np.issubdtype(dtype, np.integer):
                feeds.append(rng.integers(-100, 100, s, dtype=dtype))
            else:
                feeds.append(rng.uniform(-2.0, 2.0, s).astype(dtype))
        actual, expected = model_runner.run_sample(model, feeds)
        # Pure data movement -- must be bit-exact, no tolerance.
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# Tile
# ---------------------------------------------------------------------------
def _make_tile_model(dtype, input_shape: list[int], repeats: list[int]):
    tp = np_to_onnx_type(dtype)
    X = helper.make_tensor_value_info("X", tp, list(input_shape))
    repeats_init = numpy_helper.from_array(
        np.array(repeats, dtype=np.int64), name="repeats"
    )
    out_shape = [d * r for d, r in zip(input_shape, repeats)]
    Y = helper.make_tensor_value_info("Y", tp, out_shape)
    node = helper.make_node("Tile", ["X", "repeats"], ["Y"])
    return make_model_from_nodes([node], [X], [Y], initializers=[repeats_init])


class TestTile:
    @pytest.mark.parametrize(
        "dtype,shape,repeats",
        [
            (np.float16, [2, 3], [2, 4]),
            (np.float32, [1, 4], [3, 2]),
            (np.int32, [1, 4], [4, 1]),
            (np.int64, [1, 1, 4], [1, 2, 3]),
            # Repeats on a unit extent only: a plain broadcast.
            (np.float32, [1, 8, 1, 4, 4], [1, 1, 2, 1, 1]),
            # Repeated and kept extents mixed.
            (np.float16, [2, 3, 4], [3, 1, 2]),
            # Too many repeated extents for the broadcast form; stays hip.tile.
            (np.float32, [2, 2, 2, 2, 2], [2, 2, 2, 2, 2]),
        ],
    )
    def test_tile(self, model_runner, dtype, shape, repeats):
        model = _make_tile_model(dtype, shape, repeats)
        rng = np.random.default_rng(401)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-10, 10, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# Expand
# ---------------------------------------------------------------------------
def _make_expand_model(dtype, input_shape: list[int], out_shape: list[int]):
    tp = np_to_onnx_type(dtype)
    X = helper.make_tensor_value_info("X", tp, list(input_shape))
    shape_init = numpy_helper.from_array(
        np.array(out_shape, dtype=np.int64), name="target_shape"
    )
    Y = helper.make_tensor_value_info("Y", tp, list(out_shape))
    node = helper.make_node("Expand", ["X", "target_shape"], ["Y"])
    return make_model_from_nodes([node], [X], [Y], initializers=[shape_init])


class TestExpand:
    @pytest.mark.parametrize(
        "dtype,in_shape,out_shape",
        [
            # Broadcast leading dim
            (np.float16, [1, 8], [4, 8]),
            # Broadcast trailing dim
            (np.float32, [4, 1], [4, 8]),
            # Pure replication of a singleton
            (np.int64, [1, 1, 1], [2, 3, 4]),
            # Llama-style attention-mask expand: [1, 1, S] -> [1, H, S]
            (np.int32, [1, 1, 16], [1, 8, 16]),
            # Per-channel broadcast; the innermost run is broadcast and a
            # multiple of the vector width.
            (np.float16, [1, 6, 1, 1], [1, 6, 136, 128]),
            # Same pattern with an innermost run off the vector width.
            (np.float16, [1, 6, 1, 1], [2, 6, 17, 3]),
            # Middle broadcast with a contiguous, vectorisable innermost run.
            (np.float32, [3, 1, 64], [3, 5, 64]),
            # Middle broadcast with a short contiguous innermost run.
            (np.float32, [3, 1, 6], [3, 5, 6]),
            # Alternating broadcast and copied dims, 8-byte elements.
            (np.int64, [4, 1, 3, 1, 2], [4, 3, 3, 5, 2]),
            # Every dim collapses away.
            (np.float16, [1, 1], [1, 1]),
            # No broadcast at all: a plain copy.
            (np.float16, [5, 8], [5, 8]),
        ],
    )
    def test_expand(self, model_runner, dtype, in_shape, out_shape):
        model = _make_expand_model(dtype, in_shape, out_shape)
        rng = np.random.default_rng(402)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-10, 10, in_shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, in_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# Pad
# ---------------------------------------------------------------------------
def _make_pad_model(
    dtype,
    input_shape: list[int],
    pads: list[int],
    mode: str,
    constant_value=None,
    axes: list[int] | None = None,
):
    """ONNX-18 Pad: data, pads, constant_value?, axes?."""
    tp = np_to_onnx_type(dtype)
    X = helper.make_tensor_value_info("X", tp, list(input_shape))
    pads_init = numpy_helper.from_array(np.array(pads, dtype=np.int64), name="pads")
    initializers = [pads_init]
    input_names = ["X", "pads"]

    if constant_value is not None:
        cval_init = numpy_helper.from_array(
            np.array(constant_value, dtype=dtype), name="constant_value"
        )
        initializers.append(cval_init)
        input_names.append("constant_value")

    rank = len(input_shape)
    if axes is not None:
        if constant_value is None:
            input_names.append("")
        initializers.append(
            numpy_helper.from_array(np.array(axes, dtype=np.int64), name="axes")
        )
        input_names.append("axes")
        full = [0] * (2 * rank)
        for slot, axis in enumerate(axes):
            a = axis % rank
            full[a] = pads[slot]
            full[a + rank] = pads[slot + len(axes)]
        pads = full
    out_shape = [input_shape[i] + pads[i] + pads[i + rank] for i in range(rank)]
    Y = helper.make_tensor_value_info("Y", tp, out_shape)
    node = helper.make_node("Pad", input_names, ["Y"], mode=mode)
    return make_model_from_nodes(
        [node], [X], [Y], initializers=initializers, opset=18 if axes else 17
    )


class TestPad:
    @pytest.mark.parametrize(
        "dtype,shape,pads,cval",
        [
            (np.float16, [2, 3], [1, 1, 1, 1], 0.0),
            (np.float32, [2, 3], [0, 2, 0, 2], 0.0),
            (np.int32, [2, 3], [1, 0, 1, 0], 0),
            # Non-zero constant value (sanity)
            (np.float16, [3, 4], [0, 1, 0, 1], 1.5),
        ],
    )
    def test_pad_constant(self, model_runner, dtype, shape, pads, cval):
        model = _make_pad_model(
            dtype, shape, pads, mode="constant", constant_value=cval
        )
        rng = np.random.default_rng(403)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-10, 10, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_pad_empty_output(self, model_runner):
        """An empty input with no padding returns the same shaped empty."""
        shape = [0, 3]
        model = _make_pad_model(
            np.float32, shape, [0, 0, 0, 0], mode="constant", constant_value=2.5
        )
        x = np.empty(shape, dtype=np.float32)

        actual, expected = model_runner.run_sample(model, [x])

        assert actual[0].shape == (0, 3)
        compare_outputs(actual, expected, atol=0)

    def test_pad_empty_input_fills_output(self, model_runner):
        """Padding [0, 3] to [2, 3] fills every element with the constant."""
        shape = [0, 3]
        constant = np.float32(2.5)
        model = _make_pad_model(
            np.float32,
            shape,
            [1, 0, 1, 0],
            mode="constant",
            constant_value=constant,
        )
        x = np.empty(shape, dtype=np.float32)

        actual, expected = model_runner.run_sample(model, [x])

        assert actual[0].shape == (2, 3)
        np.testing.assert_array_equal(actual[0], np.full((2, 3), constant))
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("mode", ["reflect", "edge", "wrap"])
    def test_pad_modes(self, model_runner, mode):
        """Cover the three non-constant Pad modes on fp16 input."""
        shape = [3, 4]
        # 'reflect' requires |pad| < |dim| on each side -- pads of 1 on a
        # dim of size 3 / 4 is always safe.
        pads = [1, 1, 1, 1]
        model = _make_pad_model(np.float16, shape, pads, mode=mode)
        rng = np.random.default_rng(404)
        x = rng.uniform(-2.0, 2.0, shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    # Constant pads and fill values are resolved at compile time and passed
    # to the kernel from host memory; these cover each supported element type
    # with a non-zero fill.
    @pytest.mark.parametrize(
        "dtype,cval",
        [
            (np.float32, 2.5),
            (np.float16, -1.25),
            (np.int32, -3),
            (np.int64, 7),
        ],
    )
    def test_pad_constant_fill_nchw(self, model_runner, dtype, cval):
        shape = [1, 3, 5, 6]
        pads = [0, 0, 2, 1, 0, 0, 1, 3]
        model = _make_pad_model(
            dtype, shape, pads, mode="constant", constant_value=cval
        )
        rng = np.random.default_rng(405)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-10, 10, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("mode", ["constant", "reflect", "edge", "wrap"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_pad_modes_nchw(self, model_runner, mode, dtype):
        shape = [2, 3, 5, 6]
        pads = [0, 0, 2, 3, 0, 0, 1, 2]
        model = _make_pad_model(dtype, shape, pads, mode=mode)
        rng = np.random.default_rng(406)
        x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize(
        "axes,pads,mode,cval",
        [
            ([2, 3], [1, 2, 2, 1], "reflect", None),
            ([-1], [2, 3], "constant", 3.0),
            ([3, 1], [1, 0, 2, 1], "edge", None),
        ],
    )
    def test_pad_axes(self, model_runner, axes, pads, mode, cval):
        shape = [1, 2, 5, 6]
        model = _make_pad_model(
            np.float32, shape, pads, mode=mode, constant_value=cval, axes=axes
        )
        rng = np.random.default_rng(407)
        x = rng.uniform(-2.0, 2.0, shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("mode", ["constant", "edge"])
    def test_pad_negative_crops(self, model_runner, mode):
        """A negative pad removes elements from that side."""
        shape = [1, 2, 6, 7]
        pads = [0, 0, -1, 2, 0, 0, 1, -3]
        model = _make_pad_model(np.float32, shape, pads, mode=mode)
        rng = np.random.default_rng(408)
        x = rng.uniform(-2.0, 2.0, shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# GatherND
# ---------------------------------------------------------------------------
def _make_gather_nd_model(
    dtype,
    data_shape: list[int],
    indices_shape: list[int],
    indices: np.ndarray,
    output_shape: list[int],
    batch_dims: int = 0,
):
    """GatherND: data + indices (int64 only) -> output.

    indices is materialized as an *initializer*, not a graph input -- this
    matches how vision graphs typically feed constant index tables.
    """
    tp = np_to_onnx_type(dtype)
    X = helper.make_tensor_value_info("X", tp, list(data_shape))
    indices_init = numpy_helper.from_array(
        np.array(indices, dtype=np.int64), name="indices"
    )
    Y = helper.make_tensor_value_info("Y", tp, list(output_shape))
    attrs = {}
    if batch_dims:
        attrs["batch_dims"] = batch_dims
    node = helper.make_node("GatherND", ["X", "indices"], ["Y"], **attrs)
    return make_model_from_nodes([node], [X], [Y], initializers=[indices_init])


class TestGatherND:
    def test_gather_nd_rank2_indices_last1(self, model_runner):
        """data[4,5] f16; indices[3,1] -> output[3,5] (gather rows)."""
        data_shape = [4, 5]
        indices = np.array([[0], [3], [2]], dtype=np.int64)
        out_shape = [3, 5]
        model = _make_gather_nd_model(
            np.float16, data_shape, list(indices.shape), indices, out_shape
        )
        rng = np.random.default_rng(405)
        x = rng.uniform(-2.0, 2.0, data_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_gather_nd_rank3_indices_last2(self, model_runner):
        """data[2,3,4] f32; indices[5,2] -> output[5,4] (point gather)."""
        data_shape = [2, 3, 4]
        indices = np.array(
            [[0, 0], [0, 2], [1, 1], [1, 2], [0, 1]],
            dtype=np.int64,
        )
        out_shape = [5, 4]
        model = _make_gather_nd_model(
            np.float32, data_shape, list(indices.shape), indices, out_shape
        )
        rng = np.random.default_rng(406)
        x = rng.uniform(-2.0, 2.0, data_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_gather_nd_batch_dims_1(self, model_runner):
        """batch_dims=1 case: data[2,3,4], indices[2,2,1] -> output[2,2,4]."""
        data_shape = [2, 3, 4]
        indices = np.array(
            [[[0], [2]], [[1], [0]]],
            dtype=np.int64,
        )
        out_shape = [2, 2, 4]
        model = _make_gather_nd_model(
            np.float16,
            data_shape,
            list(indices.shape),
            indices,
            out_shape,
            batch_dims=1,
        )
        rng = np.random.default_rng(407)
        x = rng.uniform(-2.0, 2.0, data_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("dtype", [np.uint8, np.int8], ids=["u8", "i8"])
    def test_gather_nd_byte_dtypes(self, model_runner, dtype):
        """1-byte data through the shared byte-copy kernel.

        Uses the full dtype range so u8 values above 127 and negative i8
        values would be corrupted by any sign/width mix-up. The numeric
        backend disables CPU fallback, so an unsupported dtype fails the
        session instead of silently running on the CPU.
        """
        data_shape = [2, 3, 4]
        indices = np.array([[1, 2], [0, 0], [1, 0], [0, 2]], dtype=np.int64)
        out_shape = [4, 4]
        model = _make_gather_nd_model(
            dtype, data_shape, list(indices.shape), indices, out_shape
        )
        info = np.iinfo(dtype)
        x = np.linspace(info.min, info.max, num=24).round().astype(dtype)
        x = x.reshape(data_shape)
        actual, expected = model_runner.run_sample(model, [x])
        ref = x[indices[:, 0], indices[:, 1]]
        np.testing.assert_array_equal(expected[0], ref)
        assert actual[0].dtype == dtype
        np.testing.assert_array_equal(actual[0], ref)


# ---------------------------------------------------------------------------
# Slice
# ---------------------------------------------------------------------------
#
# Graph-constant parameters over static sliced axes are resolved at compile
# time: a positive step folds to `tensor.extract_slice`, and a negative step
# becomes the positive-step view of the same elements plus `hip.reverse` (one
# strided-copy launch, no readback). Parameters fed as *graph inputs*
# (non-constant) run the `hip_slice` kernel through the runtime path: D2H
# readback and host-side resolution in wrap_slice.


def _make_slice_model(
    dtype,
    input_shape: list[int],
    starts: list[int],
    ends: list[int],
    axes: list[int] | None,
    steps: list[int] | None,
    output_shape: list[int],
    constant_indices: bool,
    index_dtype=np.int64,
):
    """Build a Slice model.

    If ``constant_indices`` is True, starts/ends/axes/steps become
    initializers: positive steps fold to an extract_slice, and negative steps
    become an extract_slice plus hip.reverse. If ``constant_indices`` is
    False they become graph inputs, guaranteeing the runtime readback path.
    """
    tp = np_to_onnx_type(dtype)
    index_tp = np_to_onnx_type(index_dtype)
    X = helper.make_tensor_value_info("X", tp, list(input_shape))

    input_names = ["X", "starts", "ends"]
    inputs_list = [X]
    initializers: list = []

    if constant_indices:
        initializers.append(
            numpy_helper.from_array(np.array(starts, dtype=index_dtype), name="starts")
        )
        initializers.append(
            numpy_helper.from_array(np.array(ends, dtype=index_dtype), name="ends")
        )
    else:
        starts_vi = helper.make_tensor_value_info("starts", index_tp, [len(starts)])
        ends_vi = helper.make_tensor_value_info("ends", index_tp, [len(ends)])
        inputs_list += [starts_vi, ends_vi]

    if axes is not None:
        input_names.append("axes")
        if constant_indices:
            initializers.append(
                numpy_helper.from_array(np.array(axes, dtype=index_dtype), name="axes")
            )
        else:
            axes_vi = helper.make_tensor_value_info("axes", index_tp, [len(axes)])
            inputs_list.append(axes_vi)
    if steps is not None:
        input_names.append("steps")
        if constant_indices:
            initializers.append(
                numpy_helper.from_array(
                    np.array(steps, dtype=index_dtype), name="steps"
                )
            )
        else:
            steps_vi = helper.make_tensor_value_info("steps", index_tp, [len(steps)])
            inputs_list.append(steps_vi)

    Y = helper.make_tensor_value_info("Y", tp, list(output_shape))
    node = helper.make_node("Slice", input_names, ["Y"])
    return (
        make_model_from_nodes([node], inputs_list, [Y], initializers=initializers),
        inputs_list,
    )


class TestSlice:
    @pytest.mark.parametrize(
        "dtype,shape,starts,ends,axes,steps,out_shape",
        [
            # Plain positive-step slice on one axis (graph-input form -- forces
            # runtime kernel; the const+positive-step form folds upstream).
            (np.float16, [8, 6], [2], [6], [0], [1], [4, 6]),
            (np.float32, [4, 5, 3], [1, 0], [3, 2], [0, 2], [1, 1], [2, 5, 2]),
            (np.int32, [10], [3], [9], [0], [1], [6]),
            (np.int64, [4, 4], [0, 1], [4, 4], [0, 1], [1, 1], [4, 3]),
            # Strided positive step (still goes to runtime kernel because
            # we feed via graph inputs).
            (np.float32, [10], [0], [10], [0], [2], [5]),
            (np.float16, [6, 8], [0, 0], [6, 8], [0, 1], [2, 2], [3, 4]),
            # The kernel only moves elements, so every 1, 2, 4 and 8 byte dtype
            # takes the same path. A runtime-bounded Slice of a u8 / bool
            # [1, T] frame mask is what needs the 1-byte types.
            (np.uint8, [1, 16], [3], [11], [1], [1], [1, 8]),
            (np.uint8, [4, 8], [1, 2], [3, 6], [0, 1], [1, 1], [2, 4]),
            (np.bool_, [1, 16], [3], [11], [1], [1], [1, 8]),
            (np.int8, [12], [2], [12], [0], [3], [4]),
            (np.int16, [3, 4, 5], [0, 1], [2, 4], [0, 2], [1, 1], [2, 4, 3]),
            (np.uint16, [6, 4], [1], [6], [0], [2], [3, 4]),
            (np.float64, [5, 3], [1], [4], [0], [1], [3, 3]),
        ],
    )
    def test_slice_positive_step_runtime(
        self, model_runner, dtype, shape, starts, ends, axes, steps, out_shape
    ):
        """Starts/ends/axes/steps fed as graph inputs -- forces runtime path."""
        model, _ = _make_slice_model(
            dtype,
            shape,
            starts,
            ends,
            axes,
            steps,
            out_shape,
            constant_indices=False,
        )
        rng = np.random.default_rng(501)
        if dtype == np.bool_:
            x = rng.integers(0, 2, shape).astype(np.bool_)
        elif np.issubdtype(dtype, np.unsignedinteger):
            # Full range, so a value with the top bit set is moved too.
            x = rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype, endpoint=True)
        elif np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        starts_a = np.array(starts, dtype=np.int64)
        ends_a = np.array(ends, dtype=np.int64)
        feeds = [x, starts_a, ends_a]
        if axes is not None:
            feeds.append(np.array(axes, dtype=np.int64))
        if steps is not None:
            feeds.append(np.array(steps, dtype=np.int64))
        actual, expected = model_runner.run_sample(model, feeds)
        assert bitwise_equal(actual[0], expected[0]), "slice output is not bit-exact"

    @pytest.mark.parametrize(
        "dtype,shape,starts,ends,axes,steps,out_shape",
        [
            # Negative step with constant indices: lowered at compile time to
            # a positive-step view plus hip.reverse (one strided-copy launch,
            # no parameter readback).
            #
            # Note on the negative-end sentinel:
            #   ONNX Slice spec normalises `end += dim` for any end < 0,
            #   THEN clamps. So to express "go all the way down to index 0
            #   inclusive" with step<0 you need to pass `end = -(dim+1)`
            #   (which post-normalisation becomes -1, the "before zero"
            #   sentinel that step<0 clamping permits).
            # Reverse 6-element vector: start=5, end=-7=-(6+1) -> end=-1 ->
            #   indices [5,4,3,2,1,0], 6 elements.
            (np.float16, [6], [5], [-7], [0], [-1], [6]),
            # 2-D reverse along both axes: start=(3,4), end=(-5,-6) ->
            #   normalised (-1,-1), step=(-1,-1) -> output [4,5].
            (np.float32, [4, 5], [3, 4], [-5, -6], [0, 1], [-1, -1], [4, 5]),
            # step=-2 walking 7,5,3,1 down to 0 exclusive (so 4 elements):
            #   start=7, end=-9=-(8+1) -> end=-1, step=-2 -> 4 elements.
            (np.int32, [8], [7], [-9], [0], [-2], [4]),
            # Full flip of the last axis with the INT64 end sentinel.
            (np.float32, [2, 4, 51], [-1], [-(2**63 - 1)], [2], [-1], [2, 4, 51]),
            # step=-3 on a middle axis: indices 9, 6, 3, 0.
            (np.int64, [3, 10, 5], [9], [-(2**63 - 1)], [1], [-3], [3, 4, 5]),
            # Mixed: forward stride on one axis, reverse on another.
            (np.float16, [6, 8], [0, 6], [6, 1], [0, 1], [2, -1], [3, 5]),
        ],
    )
    def test_slice_negative_step(
        self, model_runner, dtype, shape, starts, ends, axes, steps, out_shape
    ):
        """Constant negative steps take the compile-time reverse path."""
        model, _ = _make_slice_model(
            dtype,
            shape,
            starts,
            ends,
            axes,
            steps,
            out_shape,
            constant_indices=True,
        )
        rng = np.random.default_rng(502)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        assert bitwise_equal(actual[0], expected[0]), "slice output is not bit-exact"

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_slice_flip_of_view_joined(self, model_runner, dtype):
        """Flip of an interior slice, joined back onto the source.

        The flip reads the [1:-1] view in place (strided input with an offset
        and a negated stride), and the Concat is a single hip.concat.
        """
        tp = np_to_onnx_type(dtype)
        shape = [8, 1, 192, 51]
        X = helper.make_tensor_value_info("X", tp, shape)
        Y = helper.make_tensor_value_info("Y", tp, [8, 1, 192, 100])

        def i64(name, values):
            return numpy_helper.from_array(np.array(values, dtype=np.int64), name)

        inits = [
            i64("s1", [1]),
            i64("e1", [-1]),
            i64("ax", [3]),
            i64("st1", [1]),
            i64("s2", [-1]),
            i64("e2", [-(2**63 - 1)]),
            i64("st2", [-1]),
        ]
        nodes = [
            helper.make_node("Slice", ["X", "s1", "e1", "ax", "st1"], ["inner"]),
            helper.make_node("Slice", ["inner", "s2", "e2", "ax", "st2"], ["flip"]),
            helper.make_node("Concat", ["X", "flip"], ["Y"], axis=3),
        ]
        model = make_model_from_nodes(nodes, [X], [Y], initializers=inits)
        x = np.random.default_rng(503).uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize(
        "dtype,shape,starts,ends,axes,steps,out_shape",
        [
            # Negative start, step -2, stopping before index 1: 6, 4, 2.
            (np.float16, [3, 8], [-2], [1], [1], [-2], [3, 3]),
            # A start past the end clamps to the last element; step -3 gives
            # 9, 6, 3, 0.
            (np.int64, [10], [100], [-100], [0], [-3], [4]),
            # Two axes with mixed signs: rows 4..1, columns 1 and 3.
            (np.int32, [5, 6], [4, 1], [0, 5], [0, 1], [-1, 2], [4, 2]),
            # 1-byte dtypes on both the single-axis (k1) and multi-axis paths.
            (np.uint8, [3, 8], [-2], [1], [1], [-2], [3, 3]),
            (np.uint8, [5, 6], [4, 1], [0, 5], [0, 1], [-1, 2], [4, 2]),
            (np.bool_, [3, 8], [-2], [1], [1], [-2], [3, 3]),
            (np.bool_, [5, 6], [4, 1], [0, 5], [0, 1], [-1, 2], [4, 2]),
        ],
    )
    def test_slice_negative_step_runtime(
        self, model_runner, dtype, shape, starts, ends, axes, steps, out_shape
    ):
        """Negative steps fed as graph inputs keep the runtime readback path."""
        model, _ = _make_slice_model(
            dtype,
            shape,
            starts,
            ends,
            axes,
            steps,
            out_shape,
            constant_indices=False,
        )
        rng = np.random.default_rng(506)
        if dtype == np.bool_:
            x = rng.integers(0, 2, shape).astype(np.bool_)
        elif np.issubdtype(dtype, np.unsignedinteger):
            x = rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype, endpoint=True)
        elif np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        feeds = [
            x,
            np.array(starts, dtype=np.int64),
            np.array(ends, dtype=np.int64),
            np.array(axes, dtype=np.int64),
            np.array(steps, dtype=np.int64),
        ]
        actual, expected = model_runner.run_sample(model, feeds)
        assert bitwise_equal(actual[0], expected[0]), "slice output is not bit-exact"

    # Constant negative-step slices over static inputs are resolved at compile
    # time (ONNX negative-index and clamping rules) into a positive-step view
    # plus hip.reverse, so no parameter reaches the device.
    @pytest.mark.parametrize(
        "dtype,shape,starts,ends,axes,steps,out_shape",
        [
            # Flip of the innermost axis with the INT64 end sentinel.
            (np.float32, [4, 6], [-1], [-(2**63) + 1], [1], [-1], [4, 6]),
            (np.float16, [1, 3, 4, 5], [-1], [-(2**63)], [3], [-1], [1, 3, 4, 5]),
            # Flip of an outer axis, addressed with a negative axis.
            (np.float32, [2, 3, 4], [-1], [-(2**63)], [-3], [-1], [2, 3, 4]),
            # step -3 from the last element: 9, 6, 3, 0.
            (np.int64, [10], [9], [-(2**63)], [0], [-3], [4]),
            # Negative start, step -2, stopping before index 1: 6, 4, 2.
            (np.float16, [3, 8], [-2], [1], [1], [-2], [3, 3]),
            # A start past the end clamps to the last element.
            (np.float16, [6], [100], [-100], [0], [-1], [6]),
            # Two axes with mixed signs: rows 4..1, columns 1 and 3.
            (np.int32, [5, 6], [4, 1], [0, 5], [0, 1], [-1, 2], [4, 2]),
            # Bool flip: one byte per element.
            (np.bool_, [4, 6], [-1], [-(2**63)], [1], [-1], [4, 6]),
        ],
    )
    def test_slice_negative_step_static(
        self, model_runner, dtype, shape, starts, ends, axes, steps, out_shape
    ):
        model, _ = _make_slice_model(
            dtype,
            shape,
            starts,
            ends,
            axes,
            steps,
            out_shape,
            constant_indices=True,
        )
        rng = np.random.default_rng(505)
        if dtype == np.bool_:
            x = rng.integers(0, 2, shape).astype(np.bool_)
        elif np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        assert actual[0].shape == tuple(out_shape)
        assert bitwise_equal(actual[0], expected[0]), "slice output is not bit-exact"

    def test_slice_negative_indices(self, model_runner):
        """Negative start/end with positive step -- runtime path, fp16."""
        # Slice [-3, -1) of a [6] vector with step 1 -> elements 3..4
        shape = [6]
        starts, ends, axes, steps = [-3], [-1], [0], [1]
        out_shape = [2]
        model, _ = _make_slice_model(
            np.float16,
            shape,
            starts,
            ends,
            axes,
            steps,
            out_shape,
            constant_indices=False,
        )
        rng = np.random.default_rng(503)
        x = rng.uniform(-2.0, 2.0, shape).astype(np.float16)
        feeds = [
            x,
            np.array(starts, dtype=np.int64),
            np.array(ends, dtype=np.int64),
            np.array(axes, dtype=np.int64),
            np.array(steps, dtype=np.int64),
        ]
        actual, expected = model_runner.run_sample(model, feeds)
        assert bitwise_equal(actual[0], expected[0]), "slice output is not bit-exact"

    @pytest.mark.parametrize("dtype", [np.float32, np.uint8, np.bool_])
    @pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
    def test_slice_negative_graph_indices(self, model_runner, dtype, index_dtype):
        """Graph-input indices with negative bounds, axes, and steps.

        Constants would be folded or widened before wrap_slice. Negative
        INT32 values are the sign-extension case: a zero-extended -1 is not
        a valid axis or bound.
        """
        # Axis -1 is the last dim (length 6). start=-1, end=-(6+1), step=-1
        # reverses that dim. Axis -2 reverses the length-4 dim the same way.
        shape = [4, 6]
        starts, ends, axes, steps = [-1, -1], [-5, -7], [-2, -1], [-1, -1]
        out_shape = [4, 6]
        model, _ = _make_slice_model(
            dtype,
            shape,
            starts,
            ends,
            axes,
            steps,
            out_shape,
            constant_indices=False,
            index_dtype=index_dtype,
        )
        rng = np.random.default_rng(505)
        if dtype == np.bool_:
            x = rng.integers(0, 2, shape).astype(np.bool_)
        elif np.issubdtype(dtype, np.unsignedinteger):
            x = rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype, endpoint=True)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        feeds = [
            x,
            np.array(starts, dtype=index_dtype),
            np.array(ends, dtype=index_dtype),
            np.array(axes, dtype=index_dtype),
            np.array(steps, dtype=index_dtype),
        ]
        actual, expected = model_runner.run_sample(model, feeds)
        assert bitwise_equal(actual[0], expected[0]), "slice output is not bit-exact"

    @pytest.mark.parametrize("dtype", [np.uint8, np.bool_])
    @pytest.mark.parametrize(
        "shape,starts,ends,axes,steps",
        [
            ([4, 64], [3], [9], [1], [1]),
            ([4, 64], [5], [5], [1], [1]),
            ([16, 64], [2, 3], [5, 9], [0, 1], [1, 1]),
            ([16, 64], [2, 3], [2, 9], [0, 1], [1, 1]),
        ],
        ids=["k1_short", "k1_empty", "two_axis_short", "two_axis_empty"],
    )
    def test_slice_zero_fill_one_byte(
        self, model_runner, dtype, shape, starts, ends, axes, steps
    ):
        """Empty or shorter-than-allocated 1-byte slice zeroes the tail.

        Runtime axes leave the output buffer at the full input extent, so
        reducing with ReduceSum produces the same scalar for the logical
        slice and the zero-padded buffer, while any unwritten tail changes
        the sum.
        """
        names = ["starts", "ends", "axes", "steps"]
        k = len(starts)
        model = make_model_from_nodes(
            [
                helper.make_node("Slice", ["x", *names], ["s"]),
                helper.make_node("Cast", ["s"], ["f"], to=TensorProto.FLOAT),
                helper.make_node("ReduceSum", ["f", "all"], ["y"], keepdims=0),
            ],
            [
                helper.make_tensor_value_info("x", np_to_onnx_type(dtype), shape),
                *[
                    helper.make_tensor_value_info(n, TensorProto.INT64, [k])
                    for n in names
                ],
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [])],
            initializers=[
                numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "all")
            ],
        )
        rng = np.random.default_rng(507)
        if dtype == np.bool_:
            x = rng.integers(0, 2, shape).astype(np.bool_)
        else:
            x = rng.integers(0, 256, shape, dtype=dtype)
        feeds = [
            x,
            np.array(starts, dtype=np.int64),
            np.array(ends, dtype=np.int64),
            np.array(axes, dtype=np.int64),
            np.array(steps, dtype=np.int64),
        ]
        actual, expected = model_runner.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("seq_len,total_len", [(1, 20), (3, 12), (7, 7)])
    def test_slice_mask_tail_by_sequence_length(self, model_runner, seq_len, total_len):
        """Slice(mask, -Shape(ids)[1], INT64_MAX) gating a [B, S, ...] tensor."""
        nodes = [
            helper.make_node("Shape", ["ids"], ["ids_shape"]),
            helper.make_node("Gather", ["ids_shape", "one"], ["seq"], axis=0),
            helper.make_node("Neg", ["seq"], ["start"]),
            helper.make_node("Slice", ["mask", "start", "end", "one"], ["tail"]),
            helper.make_node("Cast", ["tail"], ["keep"], to=TensorProto.BOOL),
            helper.make_node("Unsqueeze", ["keep", "axes"], ["keep4"]),
            helper.make_node("Where", ["keep4", "X", "zero"], ["Y"]),
        ]
        initializers = [
            helper.make_tensor("one", TensorProto.INT64, [1], [1]),
            helper.make_tensor("end", TensorProto.INT64, [1], [np.iinfo(np.int64).max]),
            helper.make_tensor("axes", TensorProto.INT64, [2], [2, 3]),
            helper.make_tensor("zero", TensorProto.FLOAT16, [], [0.0]),
        ]
        inputs = [
            helper.make_tensor_value_info("ids", TensorProto.INT64, ["B", "S"]),
            helper.make_tensor_value_info("mask", TensorProto.INT64, ["B", "T"]),
            helper.make_tensor_value_info("X", TensorProto.FLOAT16, ["B", "S", 4, 8]),
        ]
        outputs = [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["B", "S", 4, 8])
        ]
        model = make_model_from_nodes(nodes, inputs, outputs, initializers)

        rng = np.random.default_rng(504)
        ids = rng.integers(0, 1000, [1, seq_len], dtype=np.int64)
        mask = rng.integers(0, 2, [1, total_len], dtype=np.int64)
        x = rng.uniform(-2.0, 2.0, [1, seq_len, 4, 8]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [ids, mask, x])
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# ScatterND
# ---------------------------------------------------------------------------
def _make_scatter_nd_model(
    dtype,
    data_shape: list[int],
    indices: np.ndarray,
    updates_shape: list[int],
    reduction: str | None = None,
):
    """ScatterND: data + indices (int64, initializer) + updates -> output.

    Indices live as an initializer (matches the typical graph pattern from
    Qwen / Llama vision); data and updates are graph inputs.
    """
    tp = np_to_onnx_type(dtype)
    X = helper.make_tensor_value_info("X", tp, list(data_shape))
    U = helper.make_tensor_value_info("U", tp, list(updates_shape))
    indices_init = numpy_helper.from_array(
        np.array(indices, dtype=np.int64), name="indices"
    )
    Y = helper.make_tensor_value_info("Y", tp, list(data_shape))
    attrs = {}
    if reduction is not None:
        attrs["reduction"] = reduction
    node = helper.make_node("ScatterND", ["X", "indices", "U"], ["Y"], **attrs)
    return make_model_from_nodes([node], [X, U], [Y], initializers=[indices_init])


class TestScatterND:
    @pytest.mark.parametrize(
        "dtype",
        [np.float16, np.float32, np.int32, np.int64],
    )
    def test_scatter_nd_1d_default(self, model_runner, dtype):
        """data[8], indices[4,1] -> overwrite 4 scalars."""
        data_shape = [8]
        indices = np.array([[4], [3], [1], [7]], dtype=np.int64)
        updates_shape = [4]
        model = _make_scatter_nd_model(dtype, data_shape, indices, updates_shape)
        rng = np.random.default_rng(601)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, data_shape, dtype=dtype)
            u = rng.integers(-50, 50, updates_shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, data_shape).astype(dtype)
            u = rng.uniform(-2.0, 2.0, updates_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x, u])
        compare_outputs(actual, expected, atol=0)

    def test_scatter_nd_3d_slice(self, model_runner):
        """data[4,4,4] f16; indices[2,1] -> overwrite 2 2-D slices."""
        data_shape = [4, 4, 4]
        indices = np.array([[1], [3]], dtype=np.int64)
        updates_shape = [2, 4, 4]
        model = _make_scatter_nd_model(np.float16, data_shape, indices, updates_shape)
        rng = np.random.default_rng(602)
        x = rng.uniform(-2.0, 2.0, data_shape).astype(np.float16)
        u = rng.uniform(-2.0, 2.0, updates_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x, u])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize(
        "reduction,dtype",
        [
            ("add", np.float32),
            ("add", np.int32),
            ("mul", np.float32),
            ("min", np.float32),
            ("min", np.int32),
            ("max", np.float32),
            ("max", np.int32),
        ],
    )
    def test_scatter_nd_reductions(self, model_runner, reduction, dtype):
        """Cover the 4 reduction modes against ORT CPU reference.

        ORT CPU does NOT implement fp16/bf16 ``add`` or ``mul`` (see
        onnxruntime/core/providers/cpu/tensor/scatter_nd.cc:174-176), and
        ``ScatterNDReduction`` on the CUDA EP only supports float / fp16.
        We skip fp16 ``add``/``mul`` here because no CPU reference is
        available to compare against -- the GPU path itself is exercised
        indirectly via the fp32 + integer reduction cases (same kernel,
        same atomic-CAS code path, different bit-cast word width).
        """
        data_shape = [6]
        # Use NON-OVERLAPPING indices so the reduction result is deterministic
        # regardless of update order. (Race-correct atomic reductions still
        # produce different bit-exact results across runs when multiple
        # updates land on the same target.)
        indices = np.array([[0], [2], [4]], dtype=np.int64)
        updates_shape = [3]
        model = _make_scatter_nd_model(
            dtype, data_shape, indices, updates_shape, reduction=reduction
        )
        rng = np.random.default_rng(603)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(1, 10, data_shape, dtype=dtype)
            u = rng.integers(1, 10, updates_shape, dtype=dtype)
        else:
            x = rng.uniform(0.5, 2.0, data_shape).astype(dtype)
            u = rng.uniform(0.5, 2.0, updates_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x, u])
        # fp16 reductions go through float-domain CAS; tolerate one ulp.
        atol = 1e-3 if dtype == np.float16 else 0
        compare_outputs(actual, expected, atol=atol)

    def test_scatter_nd_negative_index(self, model_runner):
        """Negative index normalisation: -1 -> last row."""
        data_shape = [4, 3]
        indices = np.array([[-1], [0]], dtype=np.int64)
        updates_shape = [2, 3]
        model = _make_scatter_nd_model(np.float32, data_shape, indices, updates_shape)
        rng = np.random.default_rng(604)
        x = rng.uniform(-2.0, 2.0, data_shape).astype(np.float32)
        u = rng.uniform(-2.0, 2.0, updates_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x, u])
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# DepthToSpace
# ---------------------------------------------------------------------------
#
# Decomposed to expand_shape + hip.transpose + collapse_shape. blocksize 1
# is forwarded as the input. Both DCR and CRD are checked against ORT.


def _make_depth_to_space_model(dtype, shape, blocksize, mode):
    n, c, h, w = shape
    out_shape = [
        n,
        c // (blocksize * blocksize),
        h * blocksize,
        w * blocksize,
    ]
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("X", tp, list(shape))
    y = helper.make_tensor_value_info("Y", tp, out_shape)
    node = helper.make_node(
        "DepthToSpace", ["X"], ["Y"], blocksize=blocksize, mode=mode
    )
    return make_model_from_nodes([node], [x], [y])


class TestDepthToSpace:
    @pytest.mark.parametrize(
        "dtype,shape,blocksize,mode",
        [
            (np.float32, [1, 8, 2, 3], 2, "DCR"),
            (np.float16, [1, 8, 2, 3], 2, "CRD"),
            (np.int32, [2, 16, 1, 2], 4, "DCR"),
            (np.float32, [1, 4, 2, 2], 1, "CRD"),
            (np.int64, [1, 4, 2, 2], 1, "DCR"),
        ],
    )
    def test_depth_to_space(self, model_runner, dtype, shape, blocksize, mode):
        model = _make_depth_to_space_model(dtype, shape, blocksize, mode)
        rng = np.random.default_rng(900 + blocksize)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)


# ---------------------------------------------------------------------------
# SpaceToDepth
# ---------------------------------------------------------------------------
#
# Inverse of DepthToSpace DCR: expand_shape + hip.transpose + collapse_shape.
# blocksize 1 is forwarded as the input. ONNX SpaceToDepth has no mode.


def _make_space_to_depth_model(dtype, shape, blocksize):
    n, c, h, w = shape
    out_shape = [
        n,
        c * blocksize * blocksize,
        h // blocksize,
        w // blocksize,
    ]
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("X", tp, list(shape))
    y = helper.make_tensor_value_info("Y", tp, out_shape)
    node = helper.make_node("SpaceToDepth", ["X"], ["Y"], blocksize=blocksize)
    return make_model_from_nodes([node], [x], [y])


class TestSpaceToDepth:
    @pytest.mark.parametrize(
        "dtype,shape,blocksize",
        [
            (np.float32, [1, 3, 4, 6], 2),
            (np.float16, [1, 3, 8, 8], 4),
            (np.int32, [2, 1, 4, 4], 2),
            (np.float32, [1, 4, 2, 2], 1),
            (np.int64, [1, 2, 2, 2], 1),
        ],
    )
    def test_space_to_depth(self, model_runner, dtype, shape, blocksize):
        model = _make_space_to_depth_model(dtype, shape, blocksize)
        rng = np.random.default_rng(910 + blocksize)
        if np.issubdtype(dtype, np.integer):
            x = rng.integers(-50, 50, shape, dtype=dtype)
        else:
            x = rng.uniform(-2.0, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

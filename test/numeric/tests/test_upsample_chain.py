#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Nearest upsamples written as reshapes, broadcasts and transposes.

hip-recognize-nearest-upsample follows which input element each result
element of such a chain copies and replaces the chain by one nearest
hip.resize when that is what an integer upsample reads. The chains here are
the spellings exporters emit; a Tile that is not an upsample checks that the
chain is otherwise left to compute what it says. The reference is ONNX
Runtime's CPU EP running the chain op by op, and a copy must match exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}


def _i64(name, values):
    return numpy_helper.from_array(np.array(values, dtype=np.int64), name=name)


def _tile_transpose_chain(shape, fh, fw):
    """Rows, then columns, through a channels-last layout (tf2onnx)."""
    n, c, h, w = shape
    inits = [
        _i64("axis3", [3]),
        _i64("rep_h", [1, 1, 1, fh, 1]),
        _i64("shape_h", [n, h * fh, w, c]),
        _i64("rep_w", [1, 1, 1, fw, 1]),
        _i64("shape_w", [n, h * fh, w * fw, c]),
    ]
    nodes = [
        helper.make_node("Unsqueeze", ["X", "axis3"], ["u0"]),
        helper.make_node("Tile", ["u0", "rep_h"], ["t0"]),
        helper.make_node("Transpose", ["t0"], ["p0"], perm=[0, 2, 3, 4, 1]),
        helper.make_node("Reshape", ["p0", "shape_h"], ["r0"]),
        helper.make_node("Unsqueeze", ["r0", "axis3"], ["u1"]),
        helper.make_node("Tile", ["u1", "rep_w"], ["t1"]),
        helper.make_node("Reshape", ["t1", "shape_w"], ["r1"]),
        helper.make_node("Transpose", ["r1"], ["U"], perm=[0, 3, 1, 2]),
    ]
    return nodes, inits


def _expand_chain(shape, fh, fw):
    """One broadcast of both axes between two reshapes (PyTorch)."""
    n, c, h, w = shape
    inits = [
        _i64("shape6", [n, c, h, 1, w, 1]),
        _i64("expand6", [n, c, h, fh, w, fw]),
        _i64("shape4", [n, c, h * fh, w * fw]),
    ]
    nodes = [
        helper.make_node("Reshape", ["X", "shape6"], ["r0"]),
        helper.make_node("Expand", ["r0", "expand6"], ["e0"]),
        helper.make_node("Reshape", ["e0", "shape4"], ["U"]),
    ]
    return nodes, inits


def _tile_whole_axis(shape, fh, fw):
    """Tile repeats the whole axis: the same shapes, but not an upsample."""
    inits = [_i64("reps", [1, 1, fh, fw])]
    return [helper.make_node("Tile", ["X", "reps"], ["U"])], inits


_CHAINS = {
    "tile_transpose": _tile_transpose_chain,
    "expand": _expand_chain,
    "tile_whole_axis": _tile_whole_axis,
}


def _make_model(chain, shape, fh, fw, dtype, with_conv):
    n, c, h, w = shape
    onnx_type = _ONNX_TYPE[dtype]
    nodes, inits = _CHAINS[chain](shape, fh, fw)
    out_shape = [n, c, h * fh, w * fw]
    if with_conv:
        rng = np.random.default_rng(31)
        inits.append(
            numpy_helper.from_array(
                rng.uniform(-0.2, 0.2, [6, c, 3, 3]).astype(dtype), name="W"
            )
        )
        nodes.append(helper.make_node("Conv", ["U", "W"], ["Y"], pads=[1, 1, 1, 1]))
        out_shape[1] = 6
    else:
        nodes.append(helper.make_node("Identity", ["U"], ["Y"]))
    x_info = helper.make_tensor_value_info("X", onnx_type, shape)
    y_info = helper.make_tensor_value_info("Y", onnx_type, out_shape)
    return make_model_from_nodes(nodes, [x_info], [y_info], initializers=inits)


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize("chain", sorted(_CHAINS))
@pytest.mark.parametrize(
    "shape,fh,fw",
    [
        ([1, 8, 13, 13], 2, 2),
        ([2, 3, 5, 7], 3, 2),
        ([1, 16, 6, 4], 1, 4),
    ],
    ids=["2x2", "3x2_batch", "1x4"],
)
def test_upsample_chain(model_runner, chain, shape, fh, fw, dtype):
    """The chain alone: every result element is a copy, so it matches
    exactly."""
    model = _make_model(chain, shape, fh, fw, dtype, with_conv=False)
    x = np.random.default_rng(32).uniform(-2, 2, shape).astype(dtype)
    actual, expected = model_runner.run_sample(model, [x])
    compare_outputs(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize("chain", ["tile_transpose", "expand"])
def test_upsample_chain_into_conv(model_runner, chain, dtype):
    """The upsample feeds a convolution, as in a detection neck."""
    shape = [1, 8, 10, 12]
    model = _make_model(chain, shape, 2, 2, dtype, with_conv=True)
    x = np.random.default_rng(33).uniform(-1, 1, shape).astype(dtype)
    actual, expected = model_runner.run_sample(model, [x])
    tol = 2e-2 if dtype == np.float16 else 1e-4
    compare_outputs(actual, expected, atol=tol, rtol=tol)

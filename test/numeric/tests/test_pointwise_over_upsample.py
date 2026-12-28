#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pointwise ops behind nearest-neighbour Resize ops.

hip-hoist-pointwise-over-upsample runs such an op on the Resize inputs and
resizes its result once
(lib/Dialect/Hip/Transforms/HoistPointwiseOverUpsample.cpp). A nearest Resize only
copies elements, so the results are exact. The models with a linear Resize, with
inputs of two sizes, or with an operand that is not resized keep their order.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(8123)

# name -> Resize attributes
_NEAREST = {
    "asymmetric_floor": dict(
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    ),
    "half_pixel": dict(
        mode="nearest",
        coordinate_transformation_mode="half_pixel",
        nearest_mode="round_prefer_floor",
    ),
}
_LINEAR = dict(mode="linear", coordinate_transformation_mode="half_pixel")


def _resized(shape, scales):
    return [int(np.floor(d * s)) for d, s in zip(shape, scales)]


def _model(dtype, in_shapes, out_shape, resize_attrs, tail):
    """tail(Resize(Neg(x0)), Resize(Neg(x1)), ...) with Resize to `out_shape`.

    `tail(names)` returns the nodes that read the resized tensors and the name
    of the graph output.
    """
    tp = np_to_onnx_type(dtype)
    inits = [numpy_helper.from_array(np.array(out_shape, np.int64), "sizes")]
    nodes, resized = [], []
    for i in range(len(in_shapes)):
        nodes.append(helper.make_node("Neg", [f"x{i}"], [f"n{i}"]))
        nodes.append(
            helper.make_node(
                "Resize", [f"n{i}", "", "", "sizes"], [f"r{i}"], **resize_attrs
            )
        )
        resized.append(f"r{i}")
    tail_nodes, tail_inits, out = tail(resized)
    return make_model_from_nodes(
        nodes + tail_nodes,
        [
            helper.make_tensor_value_info(f"x{i}", tp, s)
            for i, s in enumerate(in_shapes)
        ],
        [helper.make_tensor_value_info(out, tp, out_shape)],
        initializers=inits + tail_inits,
        opset=18,
    )


def _binary(op):
    def tail(r):
        return [helper.make_node(op, [r[0], r[1]], ["y"])], [], "y"

    return tail


def _scalar_then_unary(dtype):
    def tail(r):
        nodes = [
            helper.make_node("Mul", [r[0], "half"], ["m"]),
            helper.make_node("Sigmoid", ["m"], ["y"]),
        ]
        return nodes, [numpy_helper.from_array(np.array(0.5, dtype), "half")], "y"

    return tail


def _square(r):
    return [helper.make_node("Mul", [r[0], r[0]], ["y"])], [], "y"


def _inputs(dtype, shapes):
    return [_RNG.uniform(-2.0, 2.0, s).astype(dtype) for s in shapes]


class TestPointwiseOverUpsample:
    @pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Max"])
    @pytest.mark.parametrize("resize", sorted(_NEAREST))
    def test_two_upsamples(self, model_runner, op, resize):
        shape = [1, 8, 6, 5]
        out = _resized(shape, [1, 1, 2, 2])
        model = _model(np.float32, [shape, shape], out, _NEAREST[resize], _binary(op))
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, [shape, shape])
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("scales", [[1, 1, 2, 2], [1, 1, 3, 2], [1, 1, 1.5, 1.5]])
    def test_scales(self, model_runner, dtype, scales):
        shape = [2, 4, 6, 8]
        out = _resized(shape, scales)
        model = _model(
            dtype, [shape, shape], out, _NEAREST["asymmetric_floor"], _binary("Add")
        )
        actual, expected = model_runner.run_sample(
            model, _inputs(dtype, [shape, shape])
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_scalar_then_unary(self, model_runner, dtype):
        shape = [1, 8, 6, 5]
        out = _resized(shape, [1, 1, 2, 2])
        model = _model(
            dtype, [shape], out, _NEAREST["half_pixel"], _scalar_then_unary(dtype)
        )
        actual, expected = model_runner.run_sample(model, _inputs(dtype, [shape]))
        tol = 1e-6 if dtype == np.float32 else 2e-3
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    def test_one_upsample_read_twice(self, model_runner):
        shape = [1, 8, 6, 5]
        out = _resized(shape, [1, 1, 2, 2])
        model = _model(np.float32, [shape], out, _NEAREST["half_pixel"], _square)
        actual, expected = model_runner.run_sample(model, _inputs(np.float32, [shape]))
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_linear_resize(self, model_runner):
        """A linear Resize interpolates: the Add stays behind the two resizes."""
        shape = [1, 8, 6, 5]
        out = _resized(shape, [1, 1, 2, 2])
        model = _model(np.float32, [shape, shape], out, _LINEAR, _binary("Add"))
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, [shape, shape])
        )
        compare_outputs(actual, expected, atol=1e-5, rtol=1e-5)

    def test_inputs_of_two_sizes(self, model_runner):
        """One input is upsampled by 2 and the other by 4: nothing moves."""
        shapes = [[1, 8, 6, 4], [1, 8, 3, 2]]
        out = [1, 8, 12, 8]
        model = _model(
            np.float32, shapes, out, _NEAREST["asymmetric_floor"], _binary("Add")
        )
        actual, expected = model_runner.run_sample(model, _inputs(np.float32, shapes))
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_downsample(self, model_runner):
        """A Resize to a smaller tensor: the Add stays behind the two resizes."""
        shape = [1, 8, 12, 8]
        out = [1, 8, 6, 4]
        model = _model(
            np.float32,
            [shape, shape],
            out,
            _NEAREST["asymmetric_floor"],
            _binary("Add"),
        )
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, [shape, shape])
        )
        compare_outputs(actual, expected, atol=0, rtol=0)


def _depth_to_space_model(dtype, shape, block, mode, op, with_conv):
    """op(DepthToSpace(a), DepthToSpace(b)): a is Neg(x0), or a 3x3 Conv of x0
    when with_conv; b is Neg(x1)."""
    tp = np_to_onnx_type(dtype)
    n, c, h, w = shape
    out_shape = [n, c // (block * block), h * block, w * block]
    inits = []
    if with_conv:
        inits.append(
            numpy_helper.from_array(
                _RNG.uniform(-0.2, 0.2, [c, c, 3, 3]).astype(dtype), "w"
            )
        )
        first = helper.make_node("Conv", ["x0", "w"], ["a"], pads=[1, 1, 1, 1])
    else:
        first = helper.make_node("Neg", ["x0"], ["a"])
    nodes = [
        first,
        helper.make_node("Neg", ["x1"], ["b"]),
        helper.make_node("DepthToSpace", ["a"], ["da"], blocksize=block, mode=mode),
        helper.make_node("DepthToSpace", ["b"], ["db"], blocksize=block, mode=mode),
        helper.make_node(op, ["da", "db"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info(f"x{i}", tp, shape) for i in range(2)],
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=inits,
        opset=18,
    )


class TestPointwiseOverDepthToSpace:
    """Both operands of a pointwise op are the same DepthToSpace of two
    tensors: the op runs on the DepthToSpace inputs and one DepthToSpace
    rearranges its result. A rearrangement only copies, so without a Conv the
    results are exact."""

    @pytest.mark.parametrize("op", ["Add", "Mul"])
    @pytest.mark.parametrize("mode", ["DCR", "CRD"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_two_depth_to_space(self, model_runner, op, mode, dtype):
        shape = [1, 16, 6, 5]
        model = _depth_to_space_model(dtype, shape, 2, mode, op, with_conv=False)
        actual, expected = model_runner.run_sample(
            model, _inputs(dtype, [shape, shape])
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_block_of_three(self, model_runner):
        shape = [2, 18, 4, 3]
        model = _depth_to_space_model(np.float32, shape, 3, "DCR", "Add", False)
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, [shape, shape])
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_conv_and_shortcut(self, model_runner, dtype):
        """An upsampling block: a Conv and a shortcut, each through a
        DepthToSpace, then added."""
        shape = [1, 16, 10, 12]
        model = _depth_to_space_model(dtype, shape, 2, "DCR", "Add", with_conv=True)
        actual, expected = model_runner.run_sample(
            model, _inputs(dtype, [shape, shape])
        )
        tol = 1e-4 if dtype == np.float32 else 3e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)


def _expand_model(dtype, in_shape, out_shape, form, two_inputs):
    """Mul(Add(B(x0), 0.5), 2) with B an Expand or a Tile to `out_shape`;
    with `two_inputs`, Add(B(x0), B(x1)) instead."""
    tp = np_to_onnx_type(dtype)
    inits = []
    if not two_inputs:
        inits += [
            numpy_helper.from_array(np.array(0.5, dtype), "half"),
            numpy_helper.from_array(np.array(2.0, dtype), "two"),
        ]
    if form == "expand":
        inits.append(numpy_helper.from_array(np.array(out_shape, np.int64), "shape"))
    else:
        reps = [o // i for o, i in zip(out_shape, in_shape)]
        inits.append(numpy_helper.from_array(np.array(reps, np.int64), "shape"))
    op = "Expand" if form == "expand" else "Tile"
    names = ["x0", "x1"] if two_inputs else ["x0"]
    nodes = [helper.make_node(op, [n, "shape"], [f"b{i}"]) for i, n in enumerate(names)]
    if two_inputs:
        nodes.append(helper.make_node("Add", ["b0", "b1"], ["y"]))
    else:
        nodes += [
            helper.make_node("Add", ["b0", "half"], ["s"]),
            helper.make_node("Mul", ["s", "two"], ["y"]),
        ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info(n, tp, in_shape) for n in names],
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=inits,
        opset=18,
    )


class TestPointwiseOverBroadcast:
    """Pointwise ops on a broadcast tensor (Expand, or a Tile, which lowers to
    a broadcast between reshapes) run on the broadcast input. Adding 0.5 and
    multiplying by 2 are exact on these values, so the results match
    exactly."""

    @pytest.mark.parametrize("form", ["expand", "tile"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_scalar_ops(self, model_runner, form, dtype):
        in_shape = [1, 8, 1, 1] if form == "expand" else [1, 8, 3, 2]
        out_shape = [1, 8, 12, 10] if form == "expand" else [1, 8, 12, 10]
        model = _expand_model(dtype, in_shape, out_shape, form, two_inputs=False)
        actual, expected = model_runner.run_sample(model, _inputs(dtype, [in_shape]))
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("form", ["expand", "tile"])
    def test_add_of_two(self, model_runner, form):
        in_shape = [2, 4, 1] if form == "expand" else [2, 4, 3]
        out_shape = [2, 4, 6]
        model = _expand_model(np.float32, in_shape, out_shape, form, two_inputs=True)
        actual, expected = model_runner.run_sample(
            model, _inputs(np.float32, [in_shape, in_shape])
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

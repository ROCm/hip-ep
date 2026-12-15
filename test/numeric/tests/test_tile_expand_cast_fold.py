#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Tile that repeats nothing, an Expand that broadcasts nothing and a Cast
to the input's own type.

The canonicalizer replaces each by its input
(lib/Dialect/Hip/IR/HipTileExpandCanonicalize.cpp and HipCastCanonicalize.cpp), so
no kernel runs for them. The ops sit between two ops that compute, so each
model has an output that only the forwarded value can produce. ONNX Runtime
removes an identity Expand and a same-type Cast before the graph reaches the
execution provider; those two models cover that path end to end as well.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(919)
_SHAPE = [1, 4, 6, 5]


def _int64(name, values):
    return numpy_helper.from_array(np.array(values, np.int64), name)


def _tile(src, dst, dtype):
    return [helper.make_node("Tile", [src, "repeats"], [dst])], [
        _int64("repeats", [1] * len(_SHAPE))
    ]


def _expand(src, dst, dtype):
    return [helper.make_node("Expand", [src, "shape"], [dst])], [
        _int64("shape", _SHAPE)
    ]


def _expand_ones(src, dst, dtype):
    return [helper.make_node("Expand", [src, "shape"], [dst])], [
        _int64("shape", [1] * len(_SHAPE))
    ]


def _cast(src, dst, dtype):
    return [helper.make_node("Cast", [src], [dst], to=np_to_onnx_type(dtype))], []


_OPS = {"tile": _tile, "expand": _expand, "expand_ones": _expand_ones, "cast": _cast}


def _model(dtype, names, computing=True, shape=None):
    """Abs -> the ops -> Neg, or the ops alone from input to output."""
    tp = np_to_onnx_type(dtype)
    shape = _SHAPE if shape is None else shape
    nodes = [helper.make_node("Abs", ["x"], ["v0"])] if computing else []
    inits = {}
    src = "v0" if computing else "x"
    for i, name in enumerate(names):
        last = i == len(names) - 1
        dst = ("m" if computing else "y") if last else f"v{i + 1}"
        op_nodes, op_inits = _OPS[name](src, dst, dtype)
        nodes += op_nodes
        inits.update({init.name: init for init in op_inits})
        src = dst
    if computing:
        nodes.append(helper.make_node("Neg", ["m"], ["y"]))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, shape)],
        initializers=list(inits.values()),
        opset=18,
    )


def _input(dtype):
    if np.issubdtype(dtype, np.integer):
        return _RNG.integers(-10, 10, _SHAPE, dtype=dtype)
    return _RNG.uniform(-2.0, 2.0, _SHAPE).astype(dtype)


class TestTileExpandCastThatCopy:
    @pytest.mark.parametrize("name", sorted(_OPS))
    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
    def test_between_computing_ops(self, model_runner, name, dtype):
        model = _model(dtype, [name])
        actual, expected = model_runner.run_sample(model, [_input(dtype)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("name", sorted(_OPS))
    def test_alone(self, model_runner, name):
        """The graph output is the graph input."""
        model = _model(np.float32, [name], computing=False)
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_chain(self, model_runner):
        """Every op in a row folds to the one source."""
        model = _model(np.float32, ["tile", "expand", "cast", "tile"])
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_dynamic_batch_tile(self, model_runner):
        """A dynamic extent: the constant repeats of 1 show the Tile copies."""
        model = _model(np.float32, ["tile"], shape=["N", 4, 6, 5])
        actual, expected = model_runner.run_sample(model, [_input(np.float32)])
        compare_outputs(actual, expected, atol=0, rtol=0)

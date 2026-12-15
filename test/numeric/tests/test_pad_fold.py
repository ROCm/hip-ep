#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pads that the compiler removes or merges.

A Pad whose amounts are all zero is replaced by its input
(lib/Dialect/Hip/IR/HipPadCanonicalize.cpp), and a constant-mode Pad merges into
the constant-mode Pad that reads it
(lib/Dialect/Hip/Transforms/fusion_pattern/pad_pad_fusion.cpp). The pads sit
between two ops that compute, so each model has an output that only the
rewritten value can produce.

The other cases keep both kernels: a Pad that shifts (a begin pad of 1 with an
end pad of -1 keeps the extent), a crop that the next Pad fills again, and two
Pads with different fill values.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(907)
_SHAPE = [1, 4, 6, 5]
_RANK = len(_SHAPE)


def _pad(src, dst, name, pads, mode="constant", value=None, dtype=np.float32):
    """One ONNX Pad node and its initializers."""
    inputs = [src, f"{name}_pads"]
    inits = [numpy_helper.from_array(np.array(pads, np.int64), f"{name}_pads")]
    if value is not None:
        inputs.append(f"{name}_value")
        inits.append(numpy_helper.from_array(np.array(value, dtype), f"{name}_value"))
    return helper.make_node("Pad", inputs, [dst], mode=mode), inits


def _padded_shape(shape, pads):
    return [shape[i] + pads[i] + pads[i + _RANK] for i in range(_RANK)]


def _model(dtype, pad_specs, computing=True):
    """Abs -> the pads -> Neg, or the pads alone from input to output."""
    tp = np_to_onnx_type(dtype)
    nodes = [helper.make_node("Abs", ["x"], ["v0"])] if computing else []
    inits = []
    shape = list(_SHAPE)
    src = "v0" if computing else "x"
    for i, spec in enumerate(pad_specs):
        last = i == len(pad_specs) - 1
        dst = ("m" if computing else "y") if last else f"v{i + 1}"
        node, node_inits = _pad(src, dst, f"p{i}", dtype=dtype, **spec)
        nodes.append(node)
        inits += node_inits
        shape = _padded_shape(shape, spec["pads"])
        src = dst
    if computing:
        nodes.append(helper.make_node("Neg", ["m"], ["y"]))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, _SHAPE)],
        [helper.make_tensor_value_info("y", tp, shape)],
        initializers=inits,
        opset=18,
    )


def _input(dtype):
    if np.issubdtype(dtype, np.integer):
        return _RNG.integers(-10, 10, _SHAPE, dtype=dtype)
    return _RNG.uniform(-2.0, 2.0, _SHAPE).astype(dtype)


def _run_exact(model_runner, model, dtype):
    actual, expected = model_runner.run_sample(model, [_input(dtype)])
    # Padding only moves elements and writes the fill value.
    compare_outputs(actual, expected, atol=0, rtol=0)


_ZERO = [0] * (2 * _RANK)


class TestPadOfZero:
    @pytest.mark.parametrize("mode", ["constant", "reflect", "edge"])
    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
    def test_between_computing_ops(self, model_runner, mode, dtype):
        model = _model(dtype, [dict(pads=_ZERO, mode=mode)])
        _run_exact(model_runner, model, dtype)

    def test_alone(self, model_runner):
        """The graph output is the graph input."""
        model = _model(np.float32, [dict(pads=_ZERO)], computing=False)
        _run_exact(model_runner, model, np.float32)

    def test_before_a_pad(self, model_runner):
        model = _model(
            np.float32, [dict(pads=_ZERO), dict(pads=[0, 0, 1, 2, 0, 0, 2, 1])]
        )
        _run_exact(model_runner, model, np.float32)


class TestPadTwice:
    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
    def test_zero_fill(self, model_runner, dtype):
        model = _model(
            dtype,
            [dict(pads=[0, 0, 1, 1, 0, 0, 1, 1]), dict(pads=[0, 0, 1, 2, 0, 1, 2, 0])],
        )
        _run_exact(model_runner, model, dtype)

    def test_same_fill_value(self, model_runner):
        model = _model(
            np.float32,
            [
                dict(pads=[0, 1, 0, 2, 0, 0, 1, 0], value=1.5),
                dict(pads=[0, 0, 2, 0, 0, 1, 0, 3], value=1.5),
            ],
        )
        _run_exact(model_runner, model, np.float32)

    def test_three_pads(self, model_runner):
        model = _model(
            np.float32,
            [
                dict(pads=[0, 0, 1, 0, 0, 0, 0, 1]),
                dict(pads=[0, 0, 0, 1, 0, 0, 1, 0]),
                dict(pads=[0, 1, 1, 1, 0, 0, 1, 1]),
            ],
        )
        _run_exact(model_runner, model, np.float32)

    def test_alone(self, model_runner):
        model = _model(
            np.float32,
            [dict(pads=[0, 0, 1, 1, 0, 0, 1, 1]), dict(pads=[0, 0, 1, 2, 0, 1, 2, 0])],
            computing=False,
        )
        _run_exact(model_runner, model, np.float32)


class TestPadsThatStay:
    def test_shift(self, model_runner):
        """A begin pad of 1 and an end pad of -1 shift the last axis."""
        model = _model(np.float32, [dict(pads=[0, 0, 0, 1, 0, 0, 0, -1])])
        _run_exact(model_runner, model, np.float32)

    def test_crop_then_pad(self, model_runner):
        """The second pad fills the column the first one cropped."""
        model = _model(
            np.float32,
            [dict(pads=[0, 0, 0, 0, 0, 0, 0, -1]), dict(pads=[0, 0, 0, 0, 0, 0, 0, 1])],
        )
        _run_exact(model_runner, model, np.float32)

    def test_different_fill_values(self, model_runner):
        model = _model(
            np.float32,
            [
                dict(pads=[0, 0, 1, 1, 0, 0, 1, 1], value=1.5),
                dict(pads=[0, 0, 1, 1, 0, 0, 1, 1], value=-2.0),
            ],
        )
        _run_exact(model_runner, model, np.float32)

    def test_reflect_after_constant(self, model_runner):
        model = _model(
            np.float32,
            [
                dict(pads=[0, 0, 1, 1, 0, 0, 1, 1]),
                dict(pads=[0, 0, 1, 1, 0, 0, 1, 1], mode="reflect"),
            ],
        )
        _run_exact(model_runner, model, np.float32)

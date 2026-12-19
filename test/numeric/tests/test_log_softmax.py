#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""LogSoftmax over the last axis.

The conversion makes it a log softmax kernel, x - max - log(sum(exp(x - max)))
(lib/Conversion/OnnxToHip/LogSoftmaxConversion.cpp), and Log(Softmax(x))
the same kernel. The wide-range inputs have elements far below the row
maximum, where Log(Softmax(x)) would return -inf in f16. The shapes take each
of the kernel's launch shapes: rows of one wave (64 / 128 / 256 lanes'
worth), short masked rows, rows held in registers and very long rows.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(7393)
_TOL = {np.float32: 1e-5, np.float16: 2e-2}


def _model(dtype, shape, axis):
    tp = np_to_onnx_type(dtype)
    attrs = {} if axis is None else {"axis": axis}
    return make_model_from_nodes(
        [helper.make_node("LogSoftmax", ["x"], ["y"], **attrs)],
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, shape)],
        opset=13,
    )


def _reference(dtype, shape, axis):
    """The same LogSoftmax computed in fp32, for element types ORT CPU has no
    LogSoftmax kernel for."""
    tp = np_to_onnx_type(dtype)
    attrs = {} if axis is None else {"axis": axis}
    nodes = [
        helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
        helper.make_node("LogSoftmax", ["xf"], ["yf"], **attrs),
        helper.make_node("Cast", ["yf"], ["y"], to=tp),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, shape)],
        opset=13,
    )


def _run(model_runner, dtype, shape, axis, x):
    actual, expected = model_runner.run_sample(
        _model(dtype, shape, axis), [x], reference_model=_reference(dtype, shape, axis)
    )
    compare_outputs(actual, expected, atol=_TOL[dtype], rtol=_TOL[dtype])


class TestLogSoftmax:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "shape,axis",
        [
            ([4, 1000], -1),
            ([4, 1000], 1),
            ([4, 1000], None),
            ([2, 8, 250], -1),
            ([2, 3, 5, 64], 3),
        ],
        ids=["rank2_neg", "rank2_pos", "rank2_default", "rank3", "rank4"],
    )
    def test_last_axis(self, model_runner, dtype, shape, axis):
        x = _RNG.uniform(-4.0, 4.0, shape).astype(dtype)
        _run(model_runner, dtype, shape, axis, x)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_wide_range(self, model_runner, dtype):
        """Logits 60 apart: the smallest probabilities are below 1e-26."""
        shape = [4, 1000]
        x = _RNG.uniform(-30.0, 30.0, shape).astype(dtype)
        _run(model_runner, dtype, shape, -1, x)

    @pytest.mark.parametrize("shape", [[4, 32], [2, 1000], [1, 40000]])
    def test_large_logits(self, model_runner, shape):
        """Logits near 1e8, where fp32 has a spacing of 8: the maximum has to
        be subtracted before the logarithm of the sum, or the sum is rounded
        away. Each row holds two values 64 apart."""
        x = np.full(shape, 1.0e8, dtype=np.float32)
        x[:, ::3] -= 64.0
        _run(model_runner, np.float32, shape, -1, x)

    def test_one_dominant_logit(self, model_runner):
        """One logit far above the rest: its log-probability is about 0 and
        the others are about minus the gap."""
        shape = [2, 64]
        x = _RNG.uniform(-1.0, 1.0, shape).astype(np.float16)
        x[:, 7] = 40.0
        _run(model_runner, np.float16, shape, -1, x)


def _log_of_softmax(dtype, shape):
    tp = np_to_onnx_type(dtype)
    return make_model_from_nodes(
        [
            helper.make_node("Softmax", ["x"], ["p"], axis=-1),
            helper.make_node("Log", ["p"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, shape)],
        opset=13,
    )


class TestLogOfSoftmax:
    """Log(Softmax(x)) runs as the log softmax kernel. The inputs keep every
    probability representable, where the two are the same value."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "shape",
        [[8, 32], [8, 256], [3, 80], [4, 5000], [2, 40000]],
        ids=["short", "one_wave", "masked", "block", "general"],
    )
    def test_log_of_softmax(self, model_runner, dtype, shape):
        x = _RNG.uniform(-3.0, 3.0, shape).astype(dtype)
        ref = _reference(dtype, shape, -1) if dtype != np.float32 else None
        actual, expected = model_runner.run_sample(
            _log_of_softmax(dtype, shape), [x], reference_model=ref
        )
        compare_outputs(actual, expected, atol=_TOL[dtype], rtol=_TOL[dtype])

    def test_far_below_max_is_finite(self, model_runner):
        """A logit 40 below the maximum: Log(Softmax) of an f16 tensor would
        be -inf there; the kernel gives the finite log-probability."""
        shape = [2, 64]
        x = _RNG.uniform(-1.0, 1.0, shape).astype(np.float16)
        x[:, 3] = -40.0
        actual, expected = model_runner.run_sample(
            _log_of_softmax(np.float16, shape),
            [x],
            reference_model=_reference(np.float16, shape, -1),
        )
        assert np.isfinite(actual[0]).all()
        compare_outputs(actual, expected, atol=_TOL[np.float16], rtol=_TOL[np.float16])

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""ReduceL1, ReduceLogSum and ReduceLogSumExp.

The conversion decomposes them to ops with HIP kernels
(lib/Conversion/OnnxToHip/ReduceL1LogSumConversion.cpp): ReduceSum of Abs,
Log of ReduceSum, and log(sum(exp(x - max))) + max. The large-value inputs of
ReduceLogSumExp would overflow exp(x) without the subtraction of the maximum.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(5519)
_TOL = {np.float32: 1e-5, np.float16: 1e-2}


def _reduced_shape(shape, axes, keepdims):
    rank = len(shape)
    reduced = set(range(rank)) if axes is None else {a % rank for a in axes}
    if keepdims:
        return [1 if i in reduced else d for i, d in enumerate(shape)]
    return [d for i, d in enumerate(shape) if i not in reduced]


def _nodes(op, axes, keepdims, src, dst):
    inits = []
    inputs = [src]
    if axes is not None:
        inits.append(numpy_helper.from_array(np.array(axes, np.int64), "axes"))
        inputs.append("axes")
    return [helper.make_node(op, inputs, [dst], keepdims=keepdims)], inits


def _model(op, dtype, shape, axes, keepdims):
    tp = np_to_onnx_type(dtype)
    nodes, inits = _nodes(op, axes, keepdims, "x", "y")
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, _reduced_shape(shape, axes, keepdims))],
        initializers=inits,
        opset=18,
    )


def _reference(op, dtype, shape, axes, keepdims):
    """The same reduction computed in fp32."""
    tp = np_to_onnx_type(dtype)
    nodes, inits = _nodes(op, axes, keepdims, "xf", "yf")
    nodes = (
        [helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT)]
        + nodes
        + [helper.make_node("Cast", ["yf"], ["y"], to=tp)]
    )
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", tp, shape)],
        [helper.make_tensor_value_info("y", tp, _reduced_shape(shape, axes, keepdims))],
        initializers=inits,
        opset=18,
    )


def _run(model_runner, op, dtype, shape, axes, keepdims, x):
    actual, expected = model_runner.run_sample(
        _model(op, dtype, shape, axes, keepdims),
        [x],
        reference_model=_reference(op, dtype, shape, axes, keepdims),
    )
    compare_outputs(actual, expected, atol=_TOL[dtype], rtol=_TOL[dtype])


_AXES = [[-1], [1], [1, 2], [0, 1, 2], None]
_AXES_IDS = ["last", "middle", "two", "all", "default"]


class TestReduceL1LogSum:
    @pytest.mark.parametrize("axes", _AXES, ids=_AXES_IDS)
    @pytest.mark.parametrize("keepdims", [1, 0])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_reduce_l1(self, model_runner, axes, keepdims, dtype):
        shape = [2, 6, 10]
        x = _RNG.uniform(-2.0, 2.0, shape).astype(dtype)
        _run(model_runner, "ReduceL1", dtype, shape, axes, keepdims, x)

    @pytest.mark.parametrize("axes", _AXES, ids=_AXES_IDS)
    @pytest.mark.parametrize("keepdims", [1, 0])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_reduce_log_sum(self, model_runner, axes, keepdims, dtype):
        shape = [2, 6, 10]
        x = _RNG.uniform(0.1, 2.0, shape).astype(dtype)
        _run(model_runner, "ReduceLogSum", dtype, shape, axes, keepdims, x)

    @pytest.mark.parametrize("axes", _AXES, ids=_AXES_IDS)
    @pytest.mark.parametrize("keepdims", [1, 0])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    def test_reduce_log_sum_exp(self, model_runner, axes, keepdims, dtype):
        shape = [2, 6, 10]
        x = _RNG.uniform(-4.0, 4.0, shape).astype(dtype)
        _run(model_runner, "ReduceLogSumExp", dtype, shape, axes, keepdims, x)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("keepdims", [1, 0])
    def test_reduce_log_sum_exp_large_values(self, model_runner, dtype, keepdims):
        """Values near 60: exp(60) is about 1e26, far above the f16 range."""
        shape = [4, 64]
        x = _RNG.uniform(40.0, 60.0, shape).astype(dtype)
        _run(model_runner, "ReduceLogSumExp", dtype, shape, [-1], keepdims, x)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("keepdims", [1, 0])
    def test_reduce_log_sum_exp_infinite(self, model_runner, dtype, keepdims):
        """Slices whose maximum is infinite: all -inf gives -inf, a +inf gives
        +inf, and a -inf beside finite values is ignored. The maximum is
        clipped before it is subtracted, or these would be inf - inf."""
        x = np.array(
            [
                [-np.inf, -np.inf, -np.inf, -np.inf],
                [np.inf, 0.0, 1.0, -2.0],
                [-np.inf, 0.5, 1.5, -1.0],
                [0.25, -0.75, 2.0, 1.0],
            ],
            dtype=dtype,
        )
        shape = list(x.shape)
        actual, _ = model_runner.run_sample(
            _model("ReduceLogSumExp", dtype, shape, [-1], keepdims),
            [x],
            reference_model=_reference("ReduceLogSumExp", dtype, shape, [-1], keepdims),
        )
        with np.errstate(divide="ignore", over="ignore"):
            want = np.log(np.exp(x.astype(np.float64)).sum(axis=-1))
        got = np.asarray(actual[0], dtype=np.float64).reshape(-1)
        assert not np.isnan(got).any(), f"NaN in {got}"
        assert np.array_equal(np.isinf(got), np.isinf(want)), f"{got} vs {want}"
        assert np.array_equal(
            np.sign(got[np.isinf(got)]), np.sign(want[np.isinf(want)])
        )
        finite = np.isfinite(want)
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=_TOL[dtype], atol=_TOL[dtype]
        )
